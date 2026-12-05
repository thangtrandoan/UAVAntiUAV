#!/usr/bin/env python3
"""Export Stage 2 AttentionPooling temporal weights & visuals on regenerated data.

Supports split execution across environments:
  - ``--mode extract``: runs Model A with temporal attention hook in PyTorch and writes JSON.
  - ``--mode render``: reads extracted JSON and renders 300-DPI PNG + PDF figures + stats CSV/JSON.
  - ``--mode all``: runs both phases sequentially.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parents[1]


def _resolve_path(path_like: str | Path) -> Path:
    p = Path(path_like)
    return p if p.is_absolute() else (ROOT_DIR / p).resolve()


def _resize_pil(im: Image.Image, size: Tuple[int, int]) -> Image.Image:
    resamp = getattr(Image, "Resampling", Image).BICUBIC
    return im.convert("RGB").resize(size, resamp)


def _write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        if fieldnames:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    print(f"[OK] Wrote CSV ({len(rows)} rows): {path}")


def _write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    print(f"[OK] Wrote JSON: {path}")


def run_extract(args: argparse.Namespace) -> None:
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))

    import torch
    from common_stage2 import (
        UAVClipPairDataset,
        build_stage2_transform,
        load_processed_pairs,
        load_stage2_config,
        reset_gpu_memory,
    )
    from stage2_models import load_stage2_checkpoint_strict

    cfg = load_stage2_config(args.config)
    proc_dir = _resolve_path(args.processed_dir)
    test_img_dir = proc_dir / "test"
    ckpt_a = _resolve_path(args.ckpt_a)
    out_json = _resolve_path(args.out_json)
    L = int(cfg.get("visualizations", {}).get("num_frames_visual", 8))

    clean_pairs = load_processed_pairs(proc_dir, split="test", clean_uav_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tfm = build_stage2_transform(cfg)

    padded_cands = sorted(
        [i for i, p in enumerate(clean_pairs) if 2 <= p["valid_after_frames"] < L],
        key=lambda i: clean_pairs[i]["valid_after_frames"],
    )
    if not padded_cands:
        raise RuntimeError(f"[FAIL] No padded short clip candidate with 2 <= valid_after_frames < {L}")
    c_padded = padded_cands[len(padded_cands) // 2]

    blur_cands = [
        i
        for i, p in enumerate(clean_pairs)
        if p["valid_after_frames"] >= L
        and len(p["attributes"]) > 8
        and p["attributes"][8] == 1
        and p["attributes"][7] == 1
        and p["sequence_id"] != clean_pairs[c_padded]["sequence_id"]
    ]
    if not blur_cands:
        raise RuntimeError(f"[FAIL] No full_blur_occlusion candidate with valid_after_frames >= {L}")
    c_blur = blur_cands[0]

    oov_cands = [
        i
        for i, p in enumerate(clean_pairs)
        if p["valid_after_frames"] >= L
        and len(p["attributes"]) > 2
        and p["attributes"][2] == 1
        and p["sequence_id"] not in {clean_pairs[c_padded]["sequence_id"], clean_pairs[c_blur]["sequence_id"]}
    ]
    if not oov_cands:
        raise RuntimeError(f"[FAIL] No full_out_of_view candidate with valid_after_frames >= {L}")
    c_oov = oov_cands[0]

    chosen_clips = [
        ("padded_short_clip", c_padded, "Clip ngắn bị đệm lặp (AttentionPooling loại khung đệm và phân bổ theo nội dung)"),
        ("full_blur_occlusion", c_blur, "Clip đủ khung có Motion Blur + Occlusion"),
        ("full_out_of_view", c_oov, "Clip đủ khung sau sự kiện Out-of-View"),
    ]

    reset_gpu_memory(device)
    model_a, audit = load_stage2_checkpoint_strict("uavreid_convnext_bcgg_mamba", ckpt_a, deploy_bcgg=True, device=device)
    model_a.set_temporal_attention_capture(True)

    extracted_clips: List[Dict[str, Any]] = []
    try:
        with torch.no_grad():
            ds = UAVClipPairDataset(
                test_img_dir, [clean_pairs[idx] for _, idx, _ in chosen_clips], tfm, num_frames=L, return_mask=True
            )
            for item_i, (tag, qi, desc) in enumerate(chosen_clips):
                qp = clean_pairs[qi]
                _, a_clip, _, _, _, _, a_mask = ds[item_i]
                _ = model_a(a_clip.unsqueeze(0).to(device), valid_mask=a_mask.unsqueeze(0).to(device))
                alpha_t = model_a.temporal_encoder.attn_pool.last_weights
                if alpha_t is None:
                    raise RuntimeError("[FAIL] AttentionPooling.last_weights returned None")
                alpha = alpha_t.squeeze(0).float().cpu().numpy()
                if not (np.isfinite(alpha).all() and abs(float(alpha.sum()) - 1.0) < 1e-4):
                    raise RuntimeError(f"[FAIL] Invalid attention weights: {alpha}")

                valid_m = min(L, qp["valid_after_frames"])
                raw_frames = list(qp["query_frames"][:L])
                padded_flags = [False] * len(raw_frames)
                while len(raw_frames) < L:
                    raw_frames.append(raw_frames[-1])
                    padded_flags.append(True)

                valid_mean = float(np.mean(alpha[:valid_m]))
                pad_mean = float(np.mean(alpha[valid_m:])) if valid_m < L else None
                extracted_clips.append(
                    {
                        "clip_tag": tag,
                        "desc": desc,
                        "sequence_id": qp["sequence_id"],
                        "event_index": int(qp["event_index"]),
                        "query_dir": qp["query_dir"],
                        "raw_frames": raw_frames,
                        "padded_flags": padded_flags,
                        "valid_frames": int(valid_m),
                        "seq_len": int(L),
                        "weights_sum": float(alpha.sum()),
                        "valid_frame_mean_weight": valid_mean,
                        "padded_frame_mean_weight": pad_mean,
                        "alpha_min": float(alpha.min()),
                        "alpha_max": float(alpha.max()),
                        "alpha_weights": [round(float(v), 6) for v in alpha],
                        "hook_verified": True,
                    }
                )
                print(
                    f"[EXTRACT] {tag}: {qp['sequence_id']} ev{qp['event_index']} valid={valid_m}/{L} "
                    f"sum={alpha.sum():.6f}"
                )
    finally:
        model_a.set_temporal_attention_capture(False)
        del model_a
        reset_gpu_memory(device)

    _write_json(
        {
            "hook_verified": True,
            "checkpoint_sha256": audit["sha256"],
            "clips": extracted_clips,
        },
        out_json,
    )


def run_render(args: argparse.Namespace) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(_resolve_path("report1/.mpl_cache")))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    proc_dir = _resolve_path(args.processed_dir)
    test_img_dir = proc_dir / "test"
    in_json = _resolve_path(args.in_json)
    out_dir = _resolve_path(args.out_dir)
    dpi = int(args.dpi)

    out_dir.mkdir(parents=True, exist_ok=True)
    for pat in ("temporal_weights_*.png", "temporal_weights_*.pdf"):
        for old_f in out_dir.glob(pat):
            old_f.unlink()

    payload = json.loads(in_json.read_text(encoding="utf-8"))
    clips = payload["clips"]
    stats_rows: List[Dict[str, Any]] = []

    for c in clips:
        tag = c["clip_tag"]
        desc = c["desc"]
        seq_id = c["sequence_id"]
        ev_idx = int(c["event_index"])
        valid_m = int(c["valid_frames"])
        L = int(c["seq_len"])
        raw_frames = c["raw_frames"]
        padded_flags = c["padded_flags"]
        alpha = np.asarray(c["alpha_weights"], dtype=np.float64)

        fig = plt.figure(figsize=(14.5, 5.2))
        gs = fig.add_gridspec(2, L, height_ratios=[1.1, 1.3], hspace=0.28, wspace=0.12)
        fig.suptitle(
            f"{desc}\n{seq_id} (event {ev_idx}, valid={valid_m}/{L} khung)",
            fontsize=11,
            fontweight="bold",
            y=0.99,
        )

        for t in range(L):
            ax_im = fig.add_subplot(gs[0, t])
            with Image.open(test_img_dir / c["query_dir"] / raw_frames[t]) as raw:
                im = _resize_pil(raw, (128, 128))
            border_col = "#DC3545" if padded_flags[t] else "#2B6CB0"
            ax_im.imshow(ImageOps.expand(im, border=4, fill=border_col))
            lbl = f"t={t+1} [PAD]" if padded_flags[t] else f"t={t+1}"
            ax_im.set_title(lbl, fontsize=9, fontweight="bold", color=border_col)
            ax_im.axis("off")

        ax_bar = fig.add_subplot(gs[1, :])
        xs = np.arange(L)
        bar_cols = ["#CBD5E0" if pf else "#2F855A" for pf in padded_flags]
        bars = ax_bar.bar(xs, alpha * 100.0, width=0.55, color=bar_cols, edgecolor="#1A202C", linewidth=0.8)
        ax_bar.axhline(100.0 / L, color="#E53E3E", linestyle="--", linewidth=1.2, label=f"Mean đều (1/{L} = {100.0/L:.1f}%)")
        ax_bar.set_xticks(xs)
        ax_bar.set_xticklabels([f"Khung {t+1}\n({'Đệm' if padded_flags[t] else 'Thật'})" for t in range(L)], fontsize=9)
        ax_bar.set_ylabel("Trọng số AttentionPooling α_t (%)", fontsize=10, fontweight="bold")
        ax_bar.set_ylim(0, max(25.0, float(np.max(alpha) * 125.0)))
        ax_bar.grid(axis="y", linestyle="--", alpha=0.4)
        ax_bar.legend(fontsize=9, loc="upper right")
        for b in bars:
            val = b.get_height()
            ax_bar.annotate(
                f"{val:.1f}%",
                (b.get_x() + b.get_width() / 2, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
                fontweight="bold",
            )

        stem = out_dir / f"temporal_weights_{tag}_{seq_id}_ev{ev_idx}"
        png_path = stem.with_suffix(".png")
        pdf_path = stem.with_suffix(".pdf")
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
        try:
            fig.savefig(pdf_path, bbox_inches="tight")
        except ImportError as exc:
            print(f"[WARN] Matplotlib PDF backend unavailable ({exc}); exporting 300-DPI PDF via PIL fallback.")
            with Image.open(png_path) as im_png:
                im_png.convert("RGB").save(pdf_path, "PDF", resolution=float(dpi))
        plt.close(fig)
        print(f"[OK] Saved temporal weights visual: {png_path} & {pdf_path}")

        stats_rows.append(
            {
                "clip_tag": tag,
                "sequence_id": seq_id,
                "event_index": ev_idx,
                "valid_frames": valid_m,
                "seq_len": L,
                "weights_sum": float(c["weights_sum"]),
                "valid_frame_mean_weight": float(c["valid_frame_mean_weight"]),
                "padded_frame_mean_weight": c["padded_frame_mean_weight"],
                "alpha_min": float(c["alpha_min"]),
                "alpha_max": float(c["alpha_max"]),
                "alpha_weights": list(c["alpha_weights"]),
                "hook_verified": True,
            }
        )

    _write_csv(
        [{k: (str(v) if isinstance(v, list) else v) for k, v in r.items()} for r in stats_rows],
        out_dir / "temporal_weights_stats.csv",
    )
    _write_json(
        {
            "hook_verified": bool(payload.get("hook_verified", True)),
            "checkpoint_sha256": payload["checkpoint_sha256"],
            "clips": stats_rows,
        },
        out_dir / "temporal_weights_stats.json",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Stage 2 AttentionPooling temporal weights & visuals")
    parser.add_argument("--mode", choices=["extract", "render", "all"], required=True)
    parser.add_argument("--config", type=str, default=str(SCRIPT_DIR / "eval_stage2_config.yaml"))
    parser.add_argument("--processed-dir", type=str, default="D:/processed")
    parser.add_argument("--ckpt-a", type=str, default="weights/convnext_bcgg_mamba/best_model.pth")
    parser.add_argument(
        "--out-json",
        type=str,
        default=str(ROOT_DIR / "report1/05_visualizations/temporal_weights/extracted_temporal_weights.json"),
    )
    parser.add_argument(
        "--in-json",
        type=str,
        default=str(ROOT_DIR / "report1/05_visualizations/temporal_weights/extracted_temporal_weights.json"),
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(ROOT_DIR / "report1/05_visualizations/temporal_weights"),
    )
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    if args.mode in ("extract", "all"):
        run_extract(args)
    if args.mode in ("render", "all"):
        run_render(args)


if __name__ == "__main__":
    main()
