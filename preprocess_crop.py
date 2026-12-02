"""Shared preprocessing, bbox size filtering, adaptive padding, and R3 AR-preserving crop/resize.

Single source of truth used by offline data pipelines (`data_pipeline.py`,
`process_rgbt_pipeline.py`, `process_uav123_pipeline.py`) and synchronized
with `train_reid.py`, `evaluate_reid.py`, and `infer.py`.
"""

import math
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms

IMNET_MEAN_RGB = (124, 116, 104)
IMNET_MEAN_BGR = (104, 116, 124)

DEFAULT_PREPROCESS_CFG = {
    "crop_size": 224,
    "min_area_ratio": 0.0005,      # 0.05% of frame area
    "max_area_ratio": 0.25,        # 25% of frame area
    "min_bbox_area_px": 256,       # >= 256 px^2 (~16x16 eq)
    "min_bbox_side_px": 6,         # reject < 6px thin slivers
    "pad_ratio_max": 0.25,         # padding ratio near min_area_ratio
    "pad_ratio_min": 0.05,         # padding ratio near max_area_ratio
    "min_pad_px": 4,               # minimum pixel padding per side
    "resize_mode": "hybrid_r3",    # "hybrid_r3" | "letterbox" | "square" | "stretch"
    "max_context_ar": 2.0,         # max real-frame context expansion factor on short side
    "min_disappear_frames": 5,     # min consecutive absent frames to emit an event
    "merge_present_gap": 12,       # interior present runs < this merged into absent during segmentation
    "min_valid_frames": 4,         # min valid frames required on both before & after clips
}

PREPROCESS_META_KEYS = tuple(DEFAULT_PREPROCESS_CFG.keys())

_INT_KEYS = {
    "crop_size",
    "min_bbox_area_px",
    "min_bbox_side_px",
    "min_pad_px",
    "min_disappear_frames",
    "merge_present_gap",
    "min_valid_frames",
}
_FLOAT_KEYS = {
    "min_area_ratio",
    "max_area_ratio",
    "pad_ratio_max",
    "pad_ratio_min",
    "max_context_ar",
}


def get_preprocess_cfg(dp_cfg=None):
    """Build a normalized preprocess config dict from `data_pipeline` config or CLI args."""
    cfg = dict(DEFAULT_PREPROCESS_CFG)
    src = dp_cfg if isinstance(dp_cfg, dict) else {}
    for k in PREPROCESS_META_KEYS:
        val = src.get(k)
        if val is None:
            continue
        if k in _INT_KEYS:
            cfg[k] = int(val)
        elif k in _FLOAT_KEYS:
            cfg[k] = float(val)
        else:
            cfg[k] = str(val)
    if src.get("bbox_padding") is not None:
        cfg["legacy_bbox_padding"] = float(src["bbox_padding"])
    else:
        cfg["legacy_bbox_padding"] = 0.2
    return cfg


def resolve_preprocess_cfg(cfg, section="infer", verbose=True):
    """Resolve preprocess config from `data_pipeline`, warning if `section` diverges."""
    dp = (cfg or {}).get("data_pipeline") or {}
    pp = get_preprocess_cfg(dp)
    sec = (cfg or {}).get(section) or {}
    if verbose and isinstance(sec, dict):
        for k in PREPROCESS_META_KEYS:
            if k in sec and sec[k] is not None and sec[k] != pp[k]:
                print(
                    f"  [!] lech {section}.{k} = {sec[k]!r} vs data_pipeline.{k} = "
                    f"{pp[k]!r} -> ep dung {pp[k]!r}"
                )
    return pp


def _visible_bbox(bbox, frame_w, frame_h):
    """Clip bbox [x, y, w, h] to frame bounds and return (vx1, vy1, vw, vh) or None."""
    if frame_w <= 0 or frame_h <= 0 or bbox is None or len(bbox) < 4:
        return None
    x, y, bw, bh = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    if bw <= 0.0 or bh <= 0.0:
        return None
    vx1 = max(0.0, x)
    vy1 = max(0.0, y)
    vx2 = min(float(frame_w), x + bw)
    vy2 = min(float(frame_h), y + bh)
    vw = vx2 - vx1
    vh = vy2 - vy1
    if vw <= 0.0 or vh <= 0.0:
        return None
    return vx1, vy1, vw, vh


def classify_bbox(bbox, frame_w, frame_h, cfg):
    """Classify a bounding box as 'invalid_box', 'too_small', 'too_large', or 'valid'."""
    vis = _visible_bbox(bbox, frame_w, frame_h)
    if vis is None:
        return "invalid_box"
    _, _, vw, vh = vis
    area_px = vw * vh
    area_ratio = area_px / float(frame_w * frame_h)
    if area_ratio > cfg["max_area_ratio"]:
        return "too_large"
    if (
        min(vw, vh) < cfg["min_bbox_side_px"]
        or area_px < cfg["min_bbox_area_px"]
        or area_ratio < cfg["min_area_ratio"]
    ):
        return "too_small"
    return "valid"


def is_bbox_valid(bbox, frame_w, frame_h, cfg):
    """Return True iff bbox passes hybrid area-ratio and pixel-floor checks."""
    return classify_bbox(bbox, frame_w, frame_h, cfg) == "valid"


def compute_adaptive_padding(bw, bh, frame_w, frame_h, cfg):
    """Scale-adaptive padding decreasing linearly in sqrt(area_ratio), bounded by frame margin."""
    area_ratio = (bw * bh) / float(max(1, frame_w * frame_h))
    sqrt_r = math.sqrt(max(area_ratio, 0.0))
    sqrt_min = math.sqrt(max(float(cfg["min_area_ratio"]), 1e-9))
    sqrt_max = math.sqrt(max(float(cfg["max_area_ratio"]), float(cfg["min_area_ratio"]) + 1e-9))
    t = min(1.0, max(0.0, (sqrt_r - sqrt_min) / (sqrt_max - sqrt_min)))
    pad_ratio = float(cfg["pad_ratio_max"]) - (
        float(cfg["pad_ratio_max"]) - float(cfg["pad_ratio_min"])
    ) * t
    min_pad = float(cfg["min_pad_px"])
    pad_w = max(bw * pad_ratio, min_pad)
    pad_h = max(bh * pad_ratio, min_pad)
    # Gently bound padding so huge bboxes never request excessive out-of-frame borders.
    pad_w = min(pad_w, max(min_pad, (frame_w - bw) * 0.5))
    pad_h = min(pad_h, max(min_pad, (frame_h - bh) * 0.5))
    return pad_w, pad_h


def crop_and_resize_uav(frame, bbox, cfg, return_raw=False):
    """Crop UAV with adaptive padding and AR-preserving R3 resize to (crop_size, crop_size)."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return (None, None) if return_raw else None
    frame_h, frame_w = frame.shape[:2]
    vis = _visible_bbox(bbox, frame_w, frame_h)
    if vis is None:
        return (None, None) if return_raw else None

    vx1, vy1, vw, vh = vis
    target = int(cfg["crop_size"])
    mode = str(cfg.get("resize_mode", "hybrid_r3"))

    if mode == "stretch":
        x, y, bw, bh = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        pad = float(cfg.get("legacy_bbox_padding", 0.2))
        pad_w = bw * pad
        pad_h = bh * pad
        x1 = int(max(0, x - pad_w))
        y1 = int(max(0, y - pad_h))
        x2 = int(min(frame_w, x + bw + pad_w))
        y2 = int(min(frame_h, y + bh + pad_h))
        if x2 <= x1 or y2 <= y1:
            return (None, None) if return_raw else None
        raw_content = frame[y1:y2, x1:x2]
        try:
            out = cv2.resize(raw_content, (target, target))
        except Exception:
            return (None, None) if return_raw else None
        return (out, raw_content) if return_raw else out

    pad_w, pad_h = compute_adaptive_padding(vw, vh, frame_w, frame_h, cfg)
    cx = vx1 + vw / 2.0
    cy = vy1 + vh / 2.0
    req_w = vw + 2.0 * pad_w
    req_h = vh + 2.0 * pad_h

    if mode == "letterbox":
        ctx_w, ctx_h = req_w, req_h
    elif mode == "square":
        side = max(req_w, req_h)
        ctx_w, ctx_h = side, side
    else:
        # hybrid_r3: expand short side using real frame context up to max_context_ar
        max_ar = max(1.0, float(cfg.get("max_context_ar", 2.0)))
        if req_w >= req_h:
            ctx_w = req_w
            ctx_h = min(req_w, req_h * max_ar)
        else:
            ctx_h = req_h
            ctx_w = min(req_h, req_w * max_ar)

    w_ctx = max(1, int(round(ctx_w)))
    h_ctx = max(1, int(round(ctx_h)))
    x1 = int(round(cx - w_ctx / 2.0))
    y1 = int(round(cy - h_ctx / 2.0))
    x2 = x1 + w_ctx
    y2 = y1 + h_ctx

    fx1 = max(0, x1)
    fy1 = max(0, y1)
    fx2 = min(frame_w, x2)
    fy2 = min(frame_h, y2)
    if fx2 <= fx1 or fy2 <= fy1:
        return (None, None) if return_raw else None

    raw_content = frame[fy1:fy2, fx1:fx2]

    # Symmetrically pad out-of-frame borders to preserve UAV centering and geometry.
    if x1 < 0 or y1 < 0 or x2 > frame_w or y2 > frame_h:
        patch = np.full((h_ctx, w_ctx, 3), IMNET_MEAN_BGR, dtype=np.uint8)
        ox = fx1 - x1
        oy = fy1 - y1
        patch[oy:oy + (fy2 - fy1), ox:ox + (fx2 - fx1)] = raw_content
    else:
        patch = raw_content

    ph, pw = patch.shape[:2]
    scale = target / float(max(pw, ph))
    new_w = max(1, min(target, int(round(pw * scale))))
    new_h = max(1, min(target, int(round(ph * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    try:
        resized = cv2.resize(patch, (new_w, new_h), interpolation=interp)
    except Exception:
        return (None, None) if return_raw else None

    if new_w == target and new_h == target:
        out = resized
    else:
        out = np.full((target, target, 3), IMNET_MEAN_BGR, dtype=np.uint8)
        pad_left = (target - new_w) // 2
        pad_top = (target - new_h) // 2
        out[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized

    return (out, raw_content) if return_raw else out


def build_effective_absent(bboxes, gt_absent, frame_w, frame_h, cfg):
    """Combine GT absent flags with hybrid bbox size filter into effective_absent (0/1)."""
    n = min(len(bboxes), len(gt_absent))
    stats = {
        "valid": 0,
        "gt_absent": 0,
        "too_small": 0,
        "too_large": 0,
        "invalid_box": 0,
    }
    eff = []
    for i in range(n):
        if gt_absent[i] == 1:
            eff.append(1)
            stats["gt_absent"] += 1
        else:
            cls = classify_bbox(bboxes[i], frame_w, frame_h, cfg)
            stats[cls] += 1
            eff.append(0 if cls == "valid" else 1)
    return eff, stats


def extract_clean_events(effective_absent, gt_absent, frame_stride, num_before, num_after, cfg):
    """Extract disappearance/reappearance events with anti-flicker closing and clean strided clips."""
    n = len(effective_absent)
    if n == 0:
        return []

    min_disappear = max(1, int(cfg.get("min_disappear_frames", 5)))
    merge_gap = max(0, int(cfg.get("merge_present_gap", 12)))
    min_valid = max(1, int(cfg.get("min_valid_frames", 4)))
    stride = max(1, int(frame_stride))

    # Step A: morphological closing of short interior present blips to suppress threshold flickering.
    seg = list(effective_absent)
    if merge_gap > 1:
        i = 0
        while i < n:
            if seg[i] == 0:
                j = i
                while j < n and seg[j] == 0:
                    j += 1
                if i > 0 and j < n and (j - i) < merge_gap:
                    for k in range(i, j):
                        seg[k] = 1
                i = j
            else:
                i += 1

    # Step B: collect all maximal absent runs (including leading/trailing for boundary marking).
    runs = []
    reappear_runs = []
    in_d = False
    ds = -1
    for i, a in enumerate(seg):
        if a == 1 and not in_d:
            in_d = True
            ds = i
        elif a == 0 and in_d:
            in_d = False
            runs.append((ds, i))
            reappear_runs.append((ds, i))
    if in_d:
        runs.append((ds, n))

    # Step C: mark long absent runs as hard sampling boundaries.
    in_long_absent = [False] * n
    for r_start, r_end in runs:
        if (r_end - r_start) >= min_disappear:
            for k in range(r_start, r_end):
                in_long_absent[k] = True

    # Step D: sample clean valid frames around each sufficiently long disappearance event.
    events_out = []
    for ds, de in reappear_runs:
        if ds == 0 or (de - ds) < min_disappear:
            continue

        bef = []
        t = ds - 1
        while t >= 0 and len(bef) < num_before and not in_long_absent[t]:
            if effective_absent[t] == 0:
                bef.append(t)
            t -= stride
        bef.sort()

        aft = []
        t = de
        while t < n and len(aft) < num_after and not in_long_absent[t]:
            if effective_absent[t] == 0:
                aft.append(t)
            t += stride

        if len(bef) >= min_valid and len(aft) >= min_valid:
            has_gt = any(gt_absent[k] == 1 for k in range(ds, de))
            events_out.append(
                {
                    "start_idx": ds,
                    "end_idx": de,
                    "duration": de - ds,
                    "before_indices": bef,
                    "after_indices": aft,
                    "event_source": "gt_absent" if has_gt else "size_filtered",
                }
            )
    return events_out


class EnsureSquareSize:
    """Top-level picklable transform ensuring a PIL RGB image is AR-preserved at (size, size)."""

    def __init__(self, size=224, fill=IMNET_MEAN_RGB):
        self.size = int(size)
        self.fill = tuple(fill)

    def __call__(self, img):
        w, h = img.size
        if w == self.size and h == self.size:
            return img
        scale = self.size / float(max(w, h))
        new_w = max(1, min(self.size, int(round(w * scale))))
        new_h = max(1, min(self.size, int(round(h * scale))))
        resized = img.resize((new_w, new_h), Image.BILINEAR)
        if new_w == self.size and new_h == self.size:
            return resized
        canvas = Image.new("RGB", (self.size, self.size), self.fill)
        canvas.paste(resized, ((self.size - new_w) // 2, (self.size - new_h) // 2))
        return canvas


def build_train_transform(pp_cfg):
    """Build training torchvision transform synchronized with `pp_cfg`."""
    crop_size = int(pp_cfg.get("crop_size", 224))
    mode = str(pp_cfg.get("resize_mode", "hybrid_r3"))
    if mode == "stretch":
        return transforms.Compose(
            [
                transforms.Resize((256, 256)),
                transforms.RandomRotation(degrees=15),
                transforms.RandomCrop((224, 224)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.3
                ),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                transforms.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3)),
            ]
        )

    return transforms.Compose(
        [
            EnsureSquareSize(size=crop_size, fill=IMNET_MEAN_RGB),
            transforms.RandomAffine(
                degrees=15,
                translate=(0.08, 0.08),
                scale=(0.90, 1.10),
                interpolation=transforms.InterpolationMode.BILINEAR,
                fill=IMNET_MEAN_RGB,
            ),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.3
            ),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3)),
        ]
    )


def build_eval_transform(pp_cfg, from_numpy=False):
    """Build eval/val/infer torchvision transform synchronized with `pp_cfg`."""
    crop_size = int(pp_cfg.get("crop_size", 224))
    mode = str(pp_cfg.get("resize_mode", "hybrid_r3"))
    if mode == "stretch":
        ops = [transforms.ToPILImage()] if from_numpy else []
        ops.extend(
            [
                transforms.Resize((256, 256)),
                transforms.CenterCrop((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        return transforms.Compose(ops)

    ops = []
    if not from_numpy:
        ops.append(EnsureSquareSize(size=crop_size, fill=IMNET_MEAN_RGB))
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return transforms.Compose(ops)
