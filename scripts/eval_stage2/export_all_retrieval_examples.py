#!/usr/bin/env python3
"""Export all Stage 2 UAV retrieval cases grouped into categorized subfolders.

Supports split execution across environments:
  - ``--mode extract``: runs PyTorch GPU inference and saves a torch-free ``.npz`` cache.
  - ``--mode render``: loads ``.npz`` cache + processed images and renders all PIL cards
    plus 3 representative 300-DPI matplotlib figures (PNG + PDF) without requiring PyTorch.
  - ``--mode all``: runs both phases sequentially in a single environment.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parents[1]

ATTR_NAMES: Dict[int, str] = {
    0: "Camera Motion",
    1: "Viewpoint Changes",
    2: "Partial Occlusion",
    3: "Full Occlusion",
    4: "Out-of-View",
    5: "Rotation",
    6: "Similar Distractors",
    7: "Illumination Variations",
    8: "Motion Blur",
    9: "Partial Target Information",
    10: "Small Object",
    11: "Fast Motion",
    12: "Scale Variations",
    13: "Aspect Ratio Variations",
    14: "Video Length",
}

FOLDER_SPECS: List[Tuple[str, str]] = [
    (
        "success_oov_beats_both",
        "Ca thành công — Out-of-View (UAVReIDNet thắng cả Model B & GASNet 1-khung)",
    ),
    (
        "success_oov_beats_model_b_only",
        "Ca thành công — Out-of-View (UAVReIDNet thắng Model B)",
    ),
    (
        "success_oov_beats_gasnet1f_only",
        "Ca thành công — Out-of-View (UAVReIDNet thắng GASNet 1-khung)",
    ),
    (
        "success_occlusion_beats_both",
        "Ca thành công — Occlusion (UAVReIDNet thắng cả Model B & GASNet 1-khung)",
    ),
    (
        "success_occlusion_beats_model_b_only",
        "Ca thành công — Occlusion (UAVReIDNet thắng Model B)",
    ),
    (
        "success_occlusion_beats_gasnet1f_only",
        "Ca thành công — Occlusion (UAVReIDNet thắng GASNet 1-khung)",
    ),
    (
        "success_other_beats_both",
        "Ca thành công — Khác (UAVReIDNet thắng cả Model B & GASNet 1-khung)",
    ),
    (
        "success_other_beats_one",
        "Ca thành công — Khác (UAVReIDNet thắng 1 baseline)",
    ),
    (
        "success_all_correct",
        "Ca thành công — Cả 3 mô hình đều đúng Rank-1",
    ),
    (
        "failure_all_miss",
        "Ca thất bại — Cả 3 mô hình đều nhầm Rank-1",
    ),
    (
        "failure_baselines_beat_model_a",
        "Ca thất bại — Baseline đúng nhưng UAVReIDNet nhầm Rank-1",
    ),
]


def _resolve_path(path_like: str | Path) -> Path:
    p = Path(path_like)
    return p if p.is_absolute() else (ROOT_DIR / p).resolve()


def _load_clean_uav_pairs_no_torch(processed_dir: Path, split: str = "test") -> List[Dict[str, Any]]:
    """Mirror ``load_processed_pairs(..., clean_uav_only=True)`` without importing torch."""
    q_path = processed_dir / f"query_{split}.json"
    g_path = processed_dir / f"gallery_{split}.json"
    if not q_path.is_file() or not g_path.is_file():
        raise FileNotFoundError(f"[FAIL] Missing query/gallery JSON under {processed_dir} for split={split!r}")

    queries = json.loads(q_path.read_text(encoding="utf-8"))
    galleries = json.loads(g_path.read_text(encoding="utf-8"))
    g_map = {(str(g["sequence_id"]), int(g["event_index"])): g for g in galleries}

    pairs: List[Dict[str, Any]] = []
    for q in queries:
        seq_id = str(q["sequence_id"])
        if not seq_id.startswith("UAV-Anti-UAV_"):
            continue
        key = (seq_id, int(q["event_index"]))
        g = g_map.get(key)
        if g is None or q.get("identity_id") is None:
            continue
        pairs.append(
            {
                "split": split,
                "origin": "uav_anti_uav",
                "sequence_id": seq_id,
                "event_index": int(q["event_index"]),
                "identity_id": int(q["identity_id"]),
                "gallery_frames": list(g.get("frames", [])),
                "gallery_dir": str(g["frame_dir"]),
                "query_frames": list(q.get("frames", [])),
                "query_dir": str(q["frame_dir"]),
                "valid_before_frames": len(g.get("frames", [])),
                "valid_after_frames": len(q.get("frames", [])),
                "gap_frames": int(q.get("disappearance_duration_frames", 0)),
                "attributes": [int(a) for a in q.get("attributes", [])],
                "language_description": str(q.get("language_description", "")),
            }
        )
    return pairs


def _write_csv(rows: Sequence[Dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        if fieldnames:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    print(f"[OK] Wrote CSV ({len(rows)} rows): {path}")
    return path


def _write_json(obj: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    print(f"[OK] Wrote JSON: {path}")
    return path


def run_extract(args: argparse.Namespace) -> None:
    """Extract embeddings on GPU/CPU and store top-5 + per-query metrics in a torch-free .npz cache."""
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))

    import torch
    from common_stage2 import (
        UAVClipPairDataset,
        build_stage2_transform,
        evaluate_uav_retrieval,
        extract_stage2_embeddings,
        load_processed_pairs,
        load_stage2_config,
        make_clip_loader,
        reset_gpu_memory,
    )
    from stage2_models import load_stage2_checkpoint_strict

    t0 = time.perf_counter()
    cfg = load_stage2_config(args.config)
    proc_dir = _resolve_path(args.processed_dir or cfg.get("processed_dir", "data/processed"))
    test_img_dir = proc_dir / "test"
    ckpt_a = _resolve_path(args.ckpt_a)
    ckpt_b = _resolve_path(args.ckpt_b)
    cache_npz = _resolve_path(args.cache_npz)
    cache_npz.parent.mkdir(parents=True, exist_ok=True)

    clean_pairs = load_processed_pairs(proc_dir, split="test", clean_uav_only=True)
    num_q = len(clean_pairs)
    num_videos = len({p["sequence_id"] for p in clean_pairs})
    print(f"[EXTRACT] Loaded {num_q} clean UAV-Anti-UAV test pairs across {num_videos} sequences from {proc_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[EXTRACT] Device: {device}")

    tfm = build_stage2_transform(cfg)
    L = int(cfg.get("eval", {}).get("primary_num_frames", 8))
    bs = int(args.batch_size)
    nw = int(args.num_workers)

    l1 = make_clip_loader(
        UAVClipPairDataset(test_img_dir, clean_pairs, tfm, num_frames=1, single_frame=True),
        batch_size=max(bs * 4, 16),
        num_workers=nw,
    )
    lm = make_clip_loader(
        UAVClipPairDataset(test_img_dir, clean_pairs, tfm, num_frames=L, return_mask=True),
        batch_size=bs,
        num_workers=nw,
    )

    print(f"[EXTRACT] Loading Model A: {ckpt_a}")
    reset_gpu_memory(device)
    ma, _ = load_stage2_checkpoint_strict("uavreid_convnext_bcgg_mamba", ckpt_a, deploy_bcgg=True, device=device)
    eg = extract_stage2_embeddings(ma, l1, device, precision="fp32", single_frame=True)["feats"]["gasnet_1frame"]
    ea = extract_stage2_embeddings(ma, lm, device, precision="fp32", single_frame=False)["feats"]["fused"]
    del ma
    reset_gpu_memory(device)

    print(f"[EXTRACT] Loading Model B: {ckpt_b}")
    mb, _ = load_stage2_checkpoint_strict("uavreid_convnext_bcgg_mean_head", ckpt_b, deploy_bcgg=True, device=device)
    eb = extract_stage2_embeddings(mb, lm, device, precision="fp32", single_frame=False)["feats"]["fused"]
    del mb
    reset_gpu_memory(device)

    qa, ga = ea["qf"], ea["gf"]
    qb, gb = eb["qf"], eb["gf"]
    qg, gg = eg["qf"], eg["gf"]

    pids = np.array([p["identity_id"] for p in clean_pairs], dtype=np.int64)
    seqs = [p["sequence_id"] for p in clean_pairs]

    res_a = evaluate_uav_retrieval(qa, ga, pids, seqs, device=device, top_k=5)
    res_b = evaluate_uav_retrieval(qb, gb, pids, seqs, device=device, top_k=5)
    res_g = evaluate_uav_retrieval(qg, gg, pids, seqs, device=device, top_k=5)

    metrics_summary = {
        "num_queries": int(num_q),
        "num_videos": int(num_videos),
        "seq_len": int(L),
        "models": {
            "uavreid_convnext_bcgg_mamba": {
                "per_query_R1": round(float(res_a["per_query_R1"]), 4),
                "per_query_mAP": round(float(res_a["per_query_mAP"]), 4),
                "per_video_R1": round(float(res_a["per_video_R1"]), 4),
                "per_video_mAP": round(float(res_a["per_video_mAP"]), 4),
            },
            "uavreid_convnext_bcgg_mean_head": {
                "per_query_R1": round(float(res_b["per_query_R1"]), 4),
                "per_query_mAP": round(float(res_b["per_query_mAP"]), 4),
                "per_video_R1": round(float(res_b["per_video_R1"]), 4),
                "per_video_mAP": round(float(res_b["per_video_mAP"]), 4),
            },
            "gasnet_1frame": {
                "per_query_R1": round(float(res_g["per_query_R1"]), 4),
                "per_query_mAP": round(float(res_g["per_query_mAP"]), 4),
                "per_video_R1": round(float(res_g["per_video_R1"]), 4),
                "per_video_mAP": round(float(res_g["per_video_mAP"]), 4),
            },
        },
    }
    print("[EXTRACT] Metrics summary:")
    print(json.dumps(metrics_summary, indent=2))

    pair_keys = [[p["sequence_id"], int(p["event_index"]), int(p["identity_id"])] for p in clean_pairs]

    np.savez_compressed(
        cache_npz,
        r1_a=(res_a["per_query"]["r1"] > 50.0).astype(np.bool_),
        r1_b=(res_b["per_query"]["r1"] > 50.0).astype(np.bool_),
        r1_g=(res_g["per_query"]["r1"] > 50.0).astype(np.bool_),
        gt_rank_a=np.asarray(res_a["per_query"]["rank1_pos"], dtype=np.int64),
        gt_rank_b=np.asarray(res_b["per_query"]["rank1_pos"], dtype=np.int64),
        gt_rank_g=np.asarray(res_g["per_query"]["rank1_pos"], dtype=np.int64),
        top5_idx_a=np.asarray(res_a["per_query"]["top_indices"], dtype=np.int64),
        top5_sim_a=np.asarray(res_a["per_query"]["top_sims"], dtype=np.float32),
        metrics_json=np.array(json.dumps(metrics_summary, ensure_ascii=False)),
        pair_keys_json=np.array(json.dumps(pair_keys, ensure_ascii=False)),
    )
    elapsed = time.perf_counter() - t0
    print(f"[OK] Saved cache to {cache_npz} in {elapsed:.2f}s")


def _find_fonts() -> Tuple[ImageFont.FreeTypeFont, ImageFont.FreeTypeFont]:
    import matplotlib

    ttf_dir = Path(matplotlib.__file__).resolve().parent / "mpl-data" / "fonts" / "ttf"
    bold_path = ttf_dir / "DejaVuSans-Bold.ttf"
    if not bold_path.is_file():
        raise FileNotFoundError(f"[FAIL] Expected DejaVuSans-Bold.ttf under {ttf_dir}")
    f_primary = ImageFont.truetype(str(bold_path), 15)
    f_secondary = ImageFont.truetype(str(bold_path), 13)
    return f_primary, f_secondary


def _resize_pil(im: Image.Image, size: Tuple[int, int]) -> Image.Image:
    resamp = getattr(Image, "Resampling", Image).BICUBIC
    return im.convert("RGB").resize(size, resamp)


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    center_x: float,
    y: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int] | str,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    draw.text((center_x - tw / 2.0, y), text, font=font, fill=fill)


def _render_pil_card(
    q_pair: Dict[str, Any],
    top5_items: List[Tuple[Dict[str, Any], float, bool]],
    test_img_dir: Path,
    out_path: Path,
    fonts: Tuple[ImageFont.FreeTypeFont, ImageFont.FreeTypeFont],
) -> None:
    f_primary, f_secondary = fonts
    w_img, h_img = 1392, 240
    canvas = Image.new("RGB", (w_img, h_img), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    # Left panel: 3 representative Query frames
    q_frames = q_pair["query_frames"][:8]
    if len(q_frames) >= 3:
        rep_names = [q_frames[0], q_frames[len(q_frames) // 2], q_frames[-1]]
    elif len(q_frames) == 2:
        rep_names = [q_frames[0], q_frames[1], q_frames[1]]
    else:
        rep_names = [q_frames[0], q_frames[0], q_frames[0]]

    strip = Image.new("RGB", (3 * 112 + 8, 112), (245, 245, 245))
    for k, fn in enumerate(rep_names):
        with Image.open(test_img_dir / q_pair["query_dir"] / fn) as raw:
            strip.paste(_resize_pil(raw, (112, 112)), (k * 116, 0))
    strip_framed = ImageOps.expand(strip, border=5, fill="#1E90FF")  # 354 x 122

    q_left = 28
    q_center = q_left + strip_framed.width / 2.0
    _draw_centered_text(
        draw,
        q_center,
        46,
        f"Query (ID: {q_pair['identity_id']} | Gap: {q_pair['gap_frames']}f)",
        f_primary,
        "#0B5394",
    )
    canvas.paste(strip_framed, (q_left, 82))

    # Vertical separator
    sep_x = 412
    draw.line([(sep_x, 16), (sep_x, 224)], fill="#CCCCCC", width=2)

    # Right panel: Top-5 Gallery matches
    g_start_x = 442
    g_step_x = 190
    for idx, (gp, sim, is_match) in enumerate(top5_items):
        rep_g = gp["gallery_frames"][-1]
        with Image.open(test_img_dir / gp["gallery_dir"] / rep_g) as raw:
            gim = _resize_pil(raw, (150, 150))
        color = "#28A745" if is_match else "#DC3545"
        status = "ĐÚNG" if is_match else "SAI"
        gim_framed = ImageOps.expand(gim, border=6, fill=color)  # 162 x 162
        gx = g_start_x + idx * g_step_x
        g_center = gx + gim_framed.width / 2.0
        _draw_centered_text(draw, g_center, 14, f"Rank-{idx + 1}: {status}", f_primary, color)
        _draw_centered_text(draw, g_center, 36, f"ID: {gp['identity_id']} | cos={sim:.3f}", f_secondary, color)
        canvas.paste(gim_framed, (gx, 62))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def _draw_matplotlib_figure(
    q_pair: Dict[str, Any],
    test_img_dir: Path,
    top5_items: List[Tuple[Dict[str, Any], float, bool]],
    stem_path: Path,
    dpi: int,
) -> Tuple[Path, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(15.5, 2.8))
    gs = fig.add_gridspec(1, 7, width_ratios=[1.8, 0.15, 1, 1, 1, 1, 1], wspace=0.14)

    ax_q = fig.add_subplot(gs[0, 0])
    q_frames = q_pair["query_frames"][:8]
    if len(q_frames) >= 3:
        rep_names = [q_frames[0], q_frames[len(q_frames) // 2], q_frames[-1]]
    elif len(q_frames) == 2:
        rep_names = [q_frames[0], q_frames[1], q_frames[1]]
    else:
        rep_names = [q_frames[0], q_frames[0], q_frames[0]]
    strip = Image.new("RGB", (3 * 112 + 8, 112), (245, 245, 245))
    for k, fn in enumerate(rep_names):
        with Image.open(test_img_dir / q_pair["query_dir"] / fn) as raw:
            strip.paste(_resize_pil(raw, (112, 112)), (k * 116, 0))
    ax_q.imshow(ImageOps.expand(strip, border=5, fill="#1E90FF"))
    ax_q.set_title(
        f"Query (ID: {q_pair['identity_id']} | Gap: {q_pair['gap_frames']}f)",
        fontsize=10,
        fontweight="bold",
        color="#0B5394",
        pad=8,
    )
    ax_q.axis("off")

    ax_sep = fig.add_subplot(gs[0, 1])
    ax_sep.axis("off")

    for idx, (gp, sim, is_match) in enumerate(top5_items):
        ax = fig.add_subplot(gs[0, idx + 2])
        rep_g = gp["gallery_frames"][-1]
        with Image.open(test_img_dir / gp["gallery_dir"] / rep_g) as raw:
            gim = _resize_pil(raw, (150, 150))
        color = "#28A745" if is_match else "#DC3545"
        status = "ĐÚNG" if is_match else "SAI"
        ax.imshow(ImageOps.expand(gim, border=6, fill=color))
        ax.set_title(
            f"Rank-{idx + 1}: {status}\nID: {gp['identity_id']} | cos={sim:.3f}",
            fontsize=10,
            fontweight="bold",
            color=color,
            pad=6,
        )
        ax.axis("off")

    stem_path.parent.mkdir(parents=True, exist_ok=True)
    png_path = stem_path.with_suffix(".png")
    pdf_path = stem_path.with_suffix(".pdf")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    try:
        fig.savefig(pdf_path, bbox_inches="tight")
    except ImportError as exc:
        print(f"[WARN] Matplotlib PDF backend unavailable ({exc}); exporting 300-DPI PDF via PIL fallback.")
        with Image.open(png_path) as im_png:
            im_png.convert("RGB").save(pdf_path, "PDF", resolution=float(dpi))
    plt.close(fig)
    print(f"[OK] Saved Stage 2 visual: {png_path} & {pdf_path}")
    return png_path, pdf_path


def _clean_output_dir(out_dir: Path) -> None:
    if not out_dir.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        return
    for folder_name, _ in FOLDER_SPECS:
        sub = out_dir / folder_name
        if sub.is_dir():
            shutil.rmtree(sub)
    for pat in ("uav_retrieval_*.png", "uav_retrieval_*.pdf"):
        for old_f in out_dir.glob(pat):
            old_f.unlink()


def run_render(args: argparse.Namespace) -> None:
    """Render all retrieval case cards into categorized subfolders + 3 representative 300-DPI figures."""
    t0 = time.perf_counter()
    os.environ.setdefault("MPLCONFIGDIR", str(_resolve_path("report1/.mpl_cache")))

    proc_dir = _resolve_path(args.processed_dir)
    test_img_dir = proc_dir / "test"
    cache_npz = _resolve_path(args.cache_npz)
    out_dir = _resolve_path(args.out_dir)
    events_csv = _resolve_path(args.events_csv) if args.events_csv else None

    clean_pairs = _load_clean_uav_pairs_no_torch(proc_dir, split="test")
    blob = np.load(cache_npz, allow_pickle=False)

    pair_keys_cache = json.loads(str(blob["pair_keys_json"].item()))
    pair_keys_disk = [[p["sequence_id"], int(p["event_index"]), int(p["identity_id"])] for p in clean_pairs]
    if pair_keys_cache != pair_keys_disk:
        raise RuntimeError(
            f"[FAIL] Cache pair keys ({len(pair_keys_cache)}) do not match disk pairs ({len(pair_keys_disk)})"
        )

    r1_a = blob["r1_a"].astype(bool)
    r1_b = blob["r1_b"].astype(bool)
    r1_g = blob["r1_g"].astype(bool)
    gt_rank_a = blob["gt_rank_a"].astype(np.int64)
    gt_rank_b = blob["gt_rank_b"].astype(np.int64)
    gt_rank_g = blob["gt_rank_g"].astype(np.int64)
    top5_idx_a = blob["top5_idx_a"].astype(np.int64)
    top5_sim_a = blob["top5_sim_a"].astype(np.float32)
    metrics_summary = json.loads(str(blob["metrics_json"].item()))

    fps_by_seq: Dict[str, float] = {}
    if events_csv is not None and events_csv.is_file():
        with events_csv.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("fps"):
                    fps_by_seq[str(r["sequence_id"])] = float(r["fps"])

    _clean_output_dir(out_dir)
    fonts = _find_fonts()

    # Categorize every query into matching folders
    folder_indices: Dict[str, List[int]] = {name: [] for name, _ in FOLDER_SPECS}
    for i, p in enumerate(clean_pairs):
        attrs = p["attributes"]
        is_oov = len(attrs) > 2 and attrs[2] == 1
        is_oc = len(attrs) > 7 and attrs[7] == 1
        a_ok = bool(r1_a[i])
        b_ok = bool(r1_b[i])
        g_ok = bool(r1_g[i])

        if a_ok:
            if b_ok and g_ok:
                folder_indices["success_all_correct"].append(i)
            else:
                if is_oov:
                    if (not b_ok) and (not g_ok):
                        folder_indices["success_oov_beats_both"].append(i)
                    elif (not b_ok) and g_ok:
                        folder_indices["success_oov_beats_model_b_only"].append(i)
                    elif b_ok and (not g_ok):
                        folder_indices["success_oov_beats_gasnet1f_only"].append(i)
                if is_oc:
                    if (not b_ok) and (not g_ok):
                        folder_indices["success_occlusion_beats_both"].append(i)
                    elif (not b_ok) and g_ok:
                        folder_indices["success_occlusion_beats_model_b_only"].append(i)
                    elif b_ok and (not g_ok):
                        folder_indices["success_occlusion_beats_gasnet1f_only"].append(i)
                if (not is_oov) and (not is_oc):
                    if (not b_ok) and (not g_ok):
                        folder_indices["success_other_beats_both"].append(i)
                    elif (not b_ok) != (not g_ok):
                        folder_indices["success_other_beats_one"].append(i)
        else:
            if (not b_ok) and (not g_ok):
                folder_indices["failure_all_miss"].append(i)
            else:
                folder_indices["failure_baselines_beat_model_a"].append(i)

    # Sort each folder and schedule rendering jobs
    render_jobs: List[Tuple[str, int, str, Dict[str, Any]]] = []
    folder_summary: Dict[str, Dict[str, int]] = {}

    for folder_name, headline in FOLDER_SPECS:
        idxs = folder_indices[folder_name]
        is_failure = folder_name.startswith("failure_")

        if is_failure:
            idxs.sort(
                key=lambda qi: (
                    1 if (len(clean_pairs[qi]["attributes"]) > 9 and clean_pairs[qi]["attributes"][9] == 1) else 0,
                    1 if (len(clean_pairs[qi]["attributes"]) > 13 and clean_pairs[qi]["attributes"][13] == 1) else 0,
                    clean_pairs[qi]["gap_frames"],
                    float(top5_sim_a[qi, 0]),
                ),
                reverse=True,
            )
        else:
            idxs.sort(
                key=lambda qi: (clean_pairs[qi]["gap_frames"], float(top5_sim_a[qi, 0])),
                reverse=True,
            )

        sub_dir = out_dir / folder_name
        sub_dir.mkdir(parents=True, exist_ok=True)
        uniq_seqs = {clean_pairs[qi]["sequence_id"] for qi in idxs}
        folder_summary[folder_name] = {
            "count": len(idxs),
            "unique_sequences": len(uniq_seqs),
        }

        for rank_pos, qi in enumerate(idxs, start=1):
            qp = clean_pairs[qi]
            attrs = qp["attributes"]
            is_oov = len(attrs) > 2 and attrs[2] == 1
            is_oc = len(attrs) > 7 and attrs[7] == 1
            is_lr = len(attrs) > 9 and attrs[9] == 1
            is_fake = len(attrs) > 13 and attrs[13] == 1
            top1_sim = float(top5_sim_a[qi, 0])
            gap_f = int(qp["gap_frames"])
            fps_v = fps_by_seq.get(qp["sequence_id"], 30.0)
            gap_s = round(gap_f / fps_v, 3) if fps_v else None

            if is_failure:
                tags = [lbl for lbl, flag in [("FAKE", is_fake), ("LR", is_lr), ("OC", is_oc), ("OV", is_oov)] if flag]
                tag_str = "-".join(tags) if tags else "OTHER"
                fname = (
                    f"{rank_pos:04d}_{tag_str}_gap{gap_f:04d}f_sim{top1_sim:.3f}_"
                    f"{qp['sequence_id']}_ev{qp['event_index']}_id{qp['identity_id']}.png"
                )
            else:
                fname = (
                    f"{rank_pos:04d}_gap{gap_f:04d}f_sim{top1_sim:.3f}_"
                    f"{qp['sequence_id']}_ev{qp['event_index']}_id{qp['identity_id']}.png"
                )

            attr_labels = [ATTR_NAMES[idx] for idx, val in enumerate(attrs) if val == 1 and idx in ATTR_NAMES]
            row_meta = {
                "folder": folder_name,
                "rank_in_folder": rank_pos,
                "filename": fname,
                "sequence_id": qp["sequence_id"],
                "event_index": qp["event_index"],
                "identity_id": qp["identity_id"],
                "gap_frames": gap_f,
                "gap_seconds": gap_s,
                "valid_after_frames": qp["valid_after_frames"],
                "attributes": ", ".join(attr_labels),
                "is_oov": is_oov,
                "is_occlusion": is_oc,
                "is_low_resolution": is_lr,
                "is_fake_uav": is_fake,
                "model_a_r1": bool(r1_a[qi]),
                "model_b_r1": bool(r1_b[qi]),
                "gasnet_1f_r1": bool(r1_g[qi]),
                "model_a_gt_rank": int(gt_rank_a[qi]),
                "model_b_gt_rank": int(gt_rank_b[qi]),
                "gasnet_1f_gt_rank": int(gt_rank_g[qi]),
                "top1_score": round(top1_sim, 6),
                "rel_path": f"{folder_name}/{fname}",
            }
            render_jobs.append((folder_name, qi, headline, row_meta))

    def _run_one(job: Tuple[str, int, str, Dict[str, Any]]) -> None:
        _, qi, _, row_meta = job
        qp = clean_pairs[qi]
        top5_items = [
            (
                clean_pairs[int(gi)],
                float(top5_sim_a[qi, k]),
                clean_pairs[int(gi)]["identity_id"] == qp["identity_id"],
            )
            for k, gi in enumerate(top5_idx_a[qi])
        ]
        _render_pil_card(
            qp,
            top5_items,
            test_img_dir,
            out_dir / row_meta["rel_path"],
            fonts,
        )

    print(f"[RENDER] Rendering {len(render_jobs)} cards across {len(FOLDER_SPECS)} folders using {args.workers} threads...")
    with ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
        list(pool.map(_run_one, render_jobs))

    index_rows = [job[3] for job in render_jobs]
    _write_csv(index_rows, out_dir / "all_candidates_index.csv")

    # Regenerate the 3 representative 300-DPI PNG + PDF figures
    ov_cands = [
        i
        for i, p in enumerate(clean_pairs)
        if len(p["attributes"]) > 2 and p["attributes"][2] == 1 and r1_a[i] and ((not r1_b[i]) or (not r1_g[i]))
    ]
    if not ov_cands:
        ov_cands = [i for i in range(len(clean_pairs)) if r1_a[i]]
    ov_cands.sort(key=lambda i: ((not r1_b[i]) and (not r1_g[i]), clean_pairs[i]["gap_frames"]), reverse=True)
    idx_ov = ov_cands[0]

    oc_cands = [
        i
        for i, p in enumerate(clean_pairs)
        if p["sequence_id"] != clean_pairs[idx_ov]["sequence_id"]
        and len(p["attributes"]) > 7
        and p["attributes"][7] == 1
        and r1_a[i]
        and ((not r1_b[i]) or (not r1_g[i]))
    ]
    if not oc_cands:
        oc_cands = [
            i
            for i, p in enumerate(clean_pairs)
            if p["sequence_id"] != clean_pairs[idx_ov]["sequence_id"] and r1_a[i]
        ]
    oc_cands.sort(key=lambda i: ((not r1_b[i]) and (not r1_g[i]), clean_pairs[i]["gap_frames"]), reverse=True)
    idx_oc = oc_cands[0] if oc_cands else ov_cands[min(1, len(ov_cands) - 1)]

    fail_cands = [
        i
        for i, p in enumerate(clean_pairs)
        if (not r1_a[i])
        and (not r1_b[i])
        and (not r1_g[i])
        and p["sequence_id"] not in {clean_pairs[idx_ov]["sequence_id"], clean_pairs[idx_oc]["sequence_id"]}
    ]
    if not fail_cands:
        fail_cands = [i for i in range(len(clean_pairs)) if not r1_a[i]]
    fail_cands.sort(
        key=lambda i: (
            clean_pairs[i]["attributes"][9] if len(clean_pairs[i]["attributes"]) > 9 else 0,
            clean_pairs[i]["attributes"][13] if len(clean_pairs[i]["attributes"]) > 13 else 0,
            clean_pairs[i]["gap_frames"],
        ),
        reverse=True,
    )
    idx_fail = fail_cands[0]

    chosen = [
        ("success_oov_long_gap", idx_ov, "Ca thành công 1 — Out-of-View (Mất dấu dài)"),
        ("success_occlusion", idx_oc, "Ca thành công 2 — Occlusion (Che khuất)"),
        ("failure_case_hard", idx_fail, "Ca thất bại — Độ phân giải thấp / Fake UAV (Cả hai cùng nhầm)"),
    ]
    rep_rows: List[Dict[str, Any]] = []
    for tag, qi, _ in chosen:
        qp = clean_pairs[qi]
        top5 = [
            (
                clean_pairs[int(gi)],
                float(top5_sim_a[qi, k]),
                clean_pairs[int(gi)]["identity_id"] == qp["identity_id"],
            )
            for k, gi in enumerate(top5_idx_a[qi])
        ]
        stem = out_dir / f"uav_retrieval_{tag}_{qp['sequence_id']}_ev{qp['event_index']}"
        png_p, pdf_p = _draw_matplotlib_figure(qp, test_img_dir, top5, stem, int(args.dpi))
        rep_rows.append(
            {
                "case_type": tag,
                "sequence_id": qp["sequence_id"],
                "event_index": qp["event_index"],
                "identity_id": qp["identity_id"],
                "gap_frames": qp["gap_frames"],
                "model_a_r1": bool(r1_a[qi]),
                "model_b_r1": bool(r1_b[qi]),
                "gasnet_1f_r1": bool(r1_g[qi]),
                "top1_score": float(top5[0][1]),
                "png_path": str(png_p),
                "pdf_path": str(pdf_p),
            }
        )

    _write_csv(rep_rows, out_dir / "retrieval_cases.csv")
    _write_json(rep_rows, out_dir / "retrieval_cases.json")

    elapsed = round(time.perf_counter() - t0, 2)
    unique_covered = len({(row["sequence_id"], row["event_index"]) for row in index_rows})
    summary_obj = {
        "dataset": "UAV-Anti-UAV Clean Test (regenerated)",
        "processed_dir": str(proc_dir),
        "num_queries": len(clean_pairs),
        "num_videos": len({p["sequence_id"] for p in clean_pairs}),
        "unique_queries_covered": unique_covered,
        "metrics_per_query_R1": {
            k: v["per_query_R1"] for k, v in metrics_summary["models"].items()
        },
        "metrics_full": metrics_summary["models"],
        "total_exported_images": len(index_rows),
        "elapsed_seconds": elapsed,
        "folders": folder_summary,
    }
    _write_json(summary_obj, out_dir / "all_candidates_summary.json")
    print(f"[OK] Render finished in {elapsed}s: {len(index_rows)} cards covering {unique_covered}/{len(clean_pairs)} queries.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export all Stage 2 UAV retrieval visualization cases by category")
    parser.add_argument("--mode", choices=["extract", "render", "all"], required=True)
    parser.add_argument("--config", type=str, default=str(SCRIPT_DIR / "eval_stage2_config.yaml"))
    parser.add_argument("--processed-dir", type=str, default="D:/processed")
    parser.add_argument("--ckpt-a", type=str, default="weights/convnext_bcgg_mamba/best_model.pth")
    parser.add_argument("--ckpt-b", type=str, default="weights/convnext_bcgg_none/best_model.pth")
    parser.add_argument("--cache-npz", type=str, default=str(ROOT_DIR / "report1/05_visualizations/uav_retrieval_examples/eval_cache.npz"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT_DIR / "report1/05_visualizations/uav_retrieval_examples"))
    parser.add_argument("--events-csv", type=str, default=str(ROOT_DIR / "report1/00_env_and_manifest/dataset_events_table.csv"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if args.mode in ("extract", "all"):
        run_extract(args)
    if args.mode in ("render", "all"):
        run_render(args)


if __name__ == "__main__":
    main()
