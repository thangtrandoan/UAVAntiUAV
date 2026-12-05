import os
import sys
import glob
import json
import shutil
import argparse
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
import cv2
import numpy as np
from tqdm import tqdm
from collections import defaultdict

from preprocess_crop import (
    DEFAULT_PREPROCESS_CFG,
    PREPROCESS_META_KEYS,
    get_preprocess_cfg,
    build_effective_absent,
    extract_clean_events,
    crop_and_resize_uav,
)

def parse_args():
    parser = argparse.ArgumentParser(description="Data Pipeline for UAV-Anti-UAV ReID")
    parser.add_argument("--data-dir", type=str, default="../UAV-Anti-UAV", help="Path to raw dataset")
    parser.add_argument("--output-dir", type=str, default="./processed", help="Path to output processed data")
    parser.add_argument("--num-before-frames", type=int, default=16, help="Number of frames before disappearance")
    parser.add_argument("--num-after-frames", type=int, default=16, help="Number of frames after reappearance")
    parser.add_argument("--frame-stride", type=int, default=1, help="Interval between sampled frames (e.g. 2 means t, t-2, t-4...)")
    parser.add_argument("--bbox-padding", type=float, default=0.2, help="Legacy padding ratio (used when resize-mode=stretch)")
    parser.add_argument("--crop-size", type=int, default=DEFAULT_PREPROCESS_CFG["crop_size"], help="Size of processed square output image")
    parser.add_argument("--min-area-ratio", type=float, default=DEFAULT_PREPROCESS_CFG["min_area_ratio"], help="Min bbox/frame area ratio")
    parser.add_argument("--max-area-ratio", type=float, default=DEFAULT_PREPROCESS_CFG["max_area_ratio"], help="Max bbox/frame area ratio")
    parser.add_argument("--min-bbox-area-px", type=int, default=DEFAULT_PREPROCESS_CFG["min_bbox_area_px"], help="Min bbox area in pixels")
    parser.add_argument("--min-bbox-side-px", type=int, default=DEFAULT_PREPROCESS_CFG["min_bbox_side_px"], help="Min bbox side length in pixels")
    parser.add_argument("--pad-ratio-max", type=float, default=DEFAULT_PREPROCESS_CFG["pad_ratio_max"], help="Adaptive padding ratio at min_area_ratio")
    parser.add_argument("--pad-ratio-min", type=float, default=DEFAULT_PREPROCESS_CFG["pad_ratio_min"], help="Adaptive padding ratio at max_area_ratio")
    parser.add_argument("--min-pad-px", type=int, default=DEFAULT_PREPROCESS_CFG["min_pad_px"], help="Minimum pixel padding per side")
    parser.add_argument("--resize-mode", type=str, default=DEFAULT_PREPROCESS_CFG["resize_mode"], help="AR resize mode: hybrid_r3 | letterbox | square | stretch")
    parser.add_argument("--max-context-ar", type=float, default=DEFAULT_PREPROCESS_CFG["max_context_ar"], help="Max context AR expansion factor in hybrid_r3")
    parser.add_argument("--min-disappear-frames", type=int, default=DEFAULT_PREPROCESS_CFG["min_disappear_frames"], help="Min consecutive absent frames to emit event")
    parser.add_argument("--merge-present-gap", type=int, default=DEFAULT_PREPROCESS_CFG["merge_present_gap"], help="Short interior present runs below this are merged")
    parser.add_argument("--min-valid-frames", type=int, default=DEFAULT_PREPROCESS_CFG["min_valid_frames"], help="Min valid frames required on before and after clips")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of processes to use")
    parser.add_argument("--config", type=str, default=None, help="Path to yaml config")
    return parser.parse_args()

def process_sequence(seq_path, output_base, split, args):
    seq_name = os.path.basename(seq_path)
    
    video_path = os.path.join(seq_path, f"{seq_name}.mp4")
    gt_path = os.path.join(seq_path, "groundtruth_rect.txt")
    absent_path = os.path.join(seq_path, "absent.txt")
    attr_path = os.path.join(seq_path, "attributes.txt")
    lang_path = os.path.join(seq_path, "language.txt")
    
    if not all(os.path.exists(p) for p in [video_path, gt_path, absent_path]):
        return {"status": "error", "message": f"Missing files in {seq_path}"}
        
    # Read files
    try:
        with open(gt_path, "r") as f:
            bboxes = []
            for line in f:
                parts = line.strip().replace(',', ' ').split()
                if len(parts) >= 4:
                    bboxes.append([int(float(p)) for p in parts[:4]])
                else:
                    bboxes.append([0, 0, 0, 0])
                    
        with open(absent_path, "r") as f:
            absent = [int(line.strip()) for line in f if line.strip().isdigit()]
            
        attributes = []
        if os.path.exists(attr_path):
            with open(attr_path, "r") as f:
                for line in f:
                    try:
                        attributes.append(int(line.strip()))
                    except ValueError:
                        pass
        
        language = ""
        if os.path.exists(lang_path):
            with open(lang_path, "r") as f:
                language = f.read().strip()
                
    except Exception as e:
        return {"status": "error", "message": f"Error reading txt files in {seq_path}: {e}"}

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if total_frames <= 0 or frame_w <= 0 or frame_h <= 0:
        cap.release()
        return {"status": "error", "message": f"Could not read video {video_path}"}

    pp_cfg = getattr(args, "pp_cfg", None) or get_preprocess_cfg(vars(args))
    min_valid = max(1, int(pp_cfg.get("min_valid_frames", 4)))

    n_seq = min(len(bboxes), len(absent), total_frames)
    bboxes_seq = bboxes[:n_seq]
    absent_seq = absent[:n_seq]

    eff_absent, filter_stats = build_effective_absent(
        bboxes_seq, absent_seq, frame_w, frame_h, pp_cfg
    )
    events = extract_clean_events(
        eff_absent,
        absent_seq,
        args.frame_stride,
        args.num_before_frames,
        args.num_after_frames,
        pp_cfg,
    )

    if not events:
        cap.release()
        return {
            "status": "skipped",
            "message": f"No valid disappearance in {seq_path}",
            "seq_name": seq_name,
            "filter_stats": filter_stats,
        }

    pairs = []

    for event_idx, ev in enumerate(events):
        before_sampled = ev["before_indices"]
        after_sampled = ev["after_indices"]
        before_set = set(before_sampled)
        needed_frames = sorted(before_sampled + after_sampled)

        if not needed_frames:
            continue

        event_out_dir = os.path.join(output_base, split, f"{seq_name}_event_{event_idx}")
        before_dir = os.path.join(event_out_dir, "before")
        after_dir = os.path.join(event_out_dir, "after")
        os.makedirs(before_dir, exist_ok=True)
        os.makedirs(after_dir, exist_ok=True)

        before_frames_files = []
        after_frames_files = []

        # Read frames
        for frame_idx in needed_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            if frame_idx >= len(bboxes_seq):
                continue

            bbox = bboxes_seq[frame_idx]
            crop = crop_and_resize_uav(frame, bbox, pp_cfg)
            if crop is None:
                continue

            frame_name = f"frame_{frame_idx:04d}.jpg"
            if frame_idx in before_set:
                out_path = os.path.join(before_dir, frame_name)
                cv2.imwrite(out_path, crop)
                before_frames_files.append(frame_name)
            else:
                out_path = os.path.join(after_dir, frame_name)
                cv2.imwrite(out_path, crop)
                after_frames_files.append(frame_name)

        if len(before_frames_files) >= min_valid and len(after_frames_files) >= min_valid:
            pairs.append({
                "sequence_id": seq_name,
                "event_index": event_idx,
                "identity_id": None, # Will be assigned later globally
                "gallery_frames": before_frames_files,
                "query_frames": after_frames_files,
                "gallery_dir": f"{seq_name}_event_{event_idx}/before",
                "query_dir": f"{seq_name}_event_{event_idx}/after",
                "disappearance_duration_frames": ev["duration"],
                "event_source": ev["event_source"],
                "language_description": language,
                "attributes": attributes
            })
        else:
            shutil.rmtree(event_out_dir, ignore_errors=True)

    cap.release()

    return {
        "status": "success",
        "seq_name": seq_name,
        "pairs": pairs,
        "attributes": attributes if pairs else [],
        "filter_stats": filter_stats,
    }

def main():
    import yaml
    args = parse_args()
    
    if args.config:
        if not os.path.exists(args.config):
            sys.exit(f"[data_pipeline] DỪNG: không tìm thấy config {args.config}")
        with open(args.config, "r") as f:
            cfg = yaml.safe_load(f)
        if "data_pipeline" not in cfg:
            sys.exit("[data_pipeline] DỪNG: config không có block `data_pipeline`.")
        dp = cfg["data_pipeline"]
        # PHẢI có `frame_stride` trong config. argparse mặc định là 1, nên nếu key
        # thiếu thì dataset bị sinh lại ở bước 1 trong khi train dùng bước 4 — sai
        # trong IM LẶNG, chỉ phát hiện khi đã sinh xong toàn bộ dữ liệu.
        if "frame_stride" not in dp:
            sys.exit(
                "[data_pipeline] DỪNG: config thiếu `data_pipeline.frame_stride`.\n"
                "  argparse mặc định là 1 -> sẽ sinh dữ liệu ở bước 1, lệch với train.\n"
                "  Điền `frame_stride` vào config rồi chạy lại."
            )
        args.data_dir = dp.get("uav_anti_uav_dir", args.data_dir)
        args.output_dir = dp.get("output_dir", args.output_dir)
        args.num_before_frames = dp.get("num_before_frames", args.num_before_frames)
        args.num_after_frames = dp.get("num_after_frames", args.num_after_frames)
        args.frame_stride = dp.get("frame_stride", args.frame_stride)
        args.bbox_padding = dp.get("bbox_padding", args.bbox_padding)
        args.num_workers = dp.get("num_workers", args.num_workers)
        args.pp_cfg = get_preprocess_cfg(dp)
        args.crop_size = args.pp_cfg["crop_size"]
        print(f"[data_pipeline] config={args.config} | frame_stride={args.frame_stride} "
              f"| num_before={args.num_before_frames} | num_after={args.num_after_frames}")
    else:
        args.pp_cfg = get_preprocess_cfg(vars(args))
        args.crop_size = args.pp_cfg["crop_size"]
        print(f"[data_pipeline] CẢNH BÁO: không truyền --config, dùng mặc định argparse "
              f"(frame_stride={args.frame_stride}). Phải khớp `data_pipeline.frame_stride` "
              f"đã dùng lúc train.")

    pp = args.pp_cfg
    print(
        f"[data_pipeline] preprocess: crop_size={pp['crop_size']} | resize_mode={pp['resize_mode']} "
        f"| area_ratio=[{pp['min_area_ratio']}, {pp['max_area_ratio']}] | min_px2={pp['min_bbox_area_px']} "
        f"| min_side={pp['min_bbox_side_px']} | pad=[{pp['pad_ratio_min']}..{pp['pad_ratio_max']}] "
        f"| max_context_ar={pp['max_context_ar']} | dis>={pp['min_disappear_frames']} "
        f"| merge_gap<{pp['merge_present_gap']} | min_valid>={pp['min_valid_frames']}"
    )
    
    train_dir = os.path.join(args.data_dir, "Train")
    test_dir = os.path.join(args.data_dir, "Test")
    
    if not os.path.exists(train_dir) and not os.path.exists(test_dir):
        print(f"Warning: {args.data_dir} does not contain Train or Test directories.")

    os.makedirs(os.path.join(args.output_dir, "train"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "test"), exist_ok=True)
    
    stats = {
        "processed_seqs": 0,
        "skipped_seqs": 0,
        "error_seqs": 0,
        "total_pairs": 0,
        "durations": [],
        "attr_counts": defaultdict(int),
        "filter_stats": defaultdict(int),
        "event_sources": defaultdict(int),
    }
    
    all_pairs_train = []
    all_pairs_test = []
    
    def process_split(split_name, split_dir, out_pairs_list):
        if not os.path.exists(split_dir):
            return
            
        seqs = sorted([d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))])
        
        tasks = []
        for seq_name in seqs:
            seq_path = os.path.join(split_dir, seq_name)
            tasks.append((seq_path, args.output_dir, split_name, args))
            
        with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
            futures = {executor.submit(process_sequence, *task): task for task in tasks}
            
            for future in tqdm(as_completed(futures), total=len(tasks), desc=f"Processing {split_name}"):
                res = future.result()
                for fk, fv in (res.get("filter_stats") or {}).items():
                    stats["filter_stats"][fk] += fv

                if res["status"] == "error":
                    stats["error_seqs"] += 1
                    print(f"Error: {res['message']}")
                elif res["status"] == "skipped":
                    stats["skipped_seqs"] += 1
                elif res["status"] == "success":
                    if res["pairs"]:
                        stats["processed_seqs"] += 1
                        out_pairs_list.extend(res["pairs"])
                        stats["total_pairs"] += len(res["pairs"])
                        
                        for p in res["pairs"]:
                            stats["durations"].append(p["disappearance_duration_frames"])
                            stats["event_sources"][p.get("event_source", "gt_absent")] += 1
                            
                        # Attribute distribution
                        attrs = res["attributes"]
                        for i, a in enumerate(attrs):
                            if a == 1:
                                stats["attr_counts"][i] += 1
                    else:
                        stats["skipped_seqs"] += 1

    process_split("train", train_dir, all_pairs_train)
    process_split("test", test_dir, all_pairs_test)
    
    # Reassign identity_id globally from 0 to N-1
    unique_seqs = set()
    for p in all_pairs_train + all_pairs_test:
        unique_seqs.add(p["sequence_id"])
        
    seq_to_id = {seq: i for i, seq in enumerate(sorted(list(unique_seqs)))}
    
    for p in all_pairs_train:
        p["identity_id"] = seq_to_id[p["sequence_id"]]
        
    for p in all_pairs_test:
        p["identity_id"] = seq_to_id[p["sequence_id"]]
    
    # Build Query and Gallery JSONs
    def build_qg(pairs_list):
        queries, galleries = [], []
        for p in pairs_list:
            # Gallery item (before disappearance)
            galleries.append({
                "sequence_id": p["sequence_id"],
                "event_index": p["event_index"],
                "identity_id": p["identity_id"],
                "frames": p["gallery_frames"],
                "frame_dir": p["gallery_dir"]
            })
            # Query item (after reappearance)
            queries.append({
                "sequence_id": p["sequence_id"],
                "event_index": p["event_index"],
                "identity_id": p["identity_id"],
                "frames": p["query_frames"],
                "frame_dir": p["query_dir"],
                "disappearance_duration_frames": p["disappearance_duration_frames"],
                "event_source": p.get("event_source", "gt_absent"),
                "language_description": p["language_description"],
                "attributes": p["attributes"]
            })
        return queries, galleries

    query_train, gallery_train = build_qg(all_pairs_train)
    query_test, gallery_test = build_qg(all_pairs_test)
    
    # Save metadata
    with open(os.path.join(args.output_dir, "query_train.json"), "w") as f:
        json.dump(query_train, f, indent=4)
    with open(os.path.join(args.output_dir, "gallery_train.json"), "w") as f:
        json.dump(gallery_train, f, indent=4)
        
    with open(os.path.join(args.output_dir, "query_test.json"), "w") as f:
        json.dump(query_test, f, indent=4)
    with open(os.path.join(args.output_dir, "gallery_test.json"), "w") as f:
        json.dump(gallery_test, f, indent=4)

    # Ghi lại tham số đã dùng để sinh dữ liệu. Bốn file JSON trên chỉ chứa TÊN FILE
    # nên không cho biết bước thời gian; nếu config đổi `frame_stride` (hoặc
    # num_before/after, bbox_padding, crop_size) mà chưa sinh lại thì train và infer
    # sẽ lệch nhau trong im lặng. `pipeline_lock.check_data_meta` đọc file này để cảnh báo.
    meta = {
        'frame_stride':      args.frame_stride,
        'num_before_frames': args.num_before_frames,
        'num_after_frames':  args.num_after_frames,
        'bbox_padding':      args.bbox_padding,
    }
    for k in PREPROCESS_META_KEYS:
        meta[k] = pp[k]
    with open(os.path.join(args.output_dir, "pipeline_meta.json"), "w") as f:
        json.dump(meta, f, indent=4)
    print(f"[data_pipeline] đã ghi pipeline_meta.json: {meta}")
        
    # Print stats
    print("\n" + "="*50)
    print("DATA PIPELINE REPORT")
    print("="*50)
    print(f"Total sequences processed successfully : {stats['processed_seqs']}")
    print(f"Total sequences skipped (no disappearance) : {stats['skipped_seqs']}")
    print(f"Total sequences with errors            : {stats['error_seqs']}")
    print(f"Total unique identities (drones)       : {len(unique_seqs)}")
    print(f"Total pairs (T_before, T_after) created: {stats['total_pairs']}")
    if stats["event_sources"]:
        print("Event Sources:")
        for sk in sorted(stats["event_sources"].keys()):
            print(f"  - {sk:<25}: {stats['event_sources'][sk]}")
    if stats["filter_stats"]:
        print("Frame Size Filter Breakdown:")
        for fk in ("valid", "gt_absent", "too_small", "too_large", "invalid_box"):
            print(f"  - {fk:<25}: {stats['filter_stats'].get(fk, 0)}")
    
    if stats["durations"]:
        avg_dur = np.mean(stats["durations"])
        min_dur = np.min(stats["durations"])
        max_dur = np.max(stats["durations"])
        print(f"\nDisappearance Duration Stats (frames):")
        print(f"  - Average : {avg_dur:.2f}")
        print(f"  - Min     : {min_dur}")
        print(f"  - Max     : {max_dur}")
        
    print("\nAttribute Distribution (Videos with feature == 1):")
    # Mapping for UAV-Anti-UAV 15 attributes (CM, VC, PO, FO, OV, ROT, SD, IV, MB, PTI, SO, FM, SV, ARV, LEN)
    attr_names = {
        0: "Camera Motion", 1: "Viewpoint Changes", 2: "Partial Occlusion",
        3: "Full Occlusion", 4: "Out-of-View", 5: "Rotation",
        6: "Similar Distractors", 7: "Illumination Variations", 8: "Motion Blur",
        9: "Partial Target Information", 10: "Small Object", 11: "Fast Motion",
        12: "Scale Variations", 13: "Aspect Ratio Variations", 14: "Video Length"
    }
    
    for i in sorted(stats["attr_counts"].keys()):
        count = stats["attr_counts"][i]
        name = attr_names.get(i, f"Attribute_{i}")
        print(f"  - {name:<25}: {count}")
    print("="*50)

if __name__ == "__main__":
    main()
