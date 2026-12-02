import os
import json
import shutil
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import cv2
from tqdm import tqdm
import yaml

from preprocess_crop import (
    DEFAULT_PREPROCESS_CFG,
    get_preprocess_cfg,
    build_effective_absent,
    extract_clean_events,
    crop_and_resize_uav,
)

def process_sequence(
    anno_name,
    uav123_data_dir,
    output_base,
    split,
    start_frame=1,
    num_before_frames=16,
    num_after_frames=16,
    frame_stride=1,
    pp_cfg=None,
):
    anno_dir = os.path.join(uav123_data_dir, "anno", "UAV123")
    seq_dir_base = os.path.join(uav123_data_dir, "data_seq", "UAV123")
    
    anno_path = os.path.join(anno_dir, f"{anno_name}.txt")
    att_path = os.path.join(anno_dir, "att", f"{anno_name}.txt")
    
    # Determine image folder
    img_folder = os.path.join(seq_dir_base, anno_name)
    if not os.path.exists(img_folder):
        base_name = anno_name.rsplit('_', 1)[0]
        img_folder = os.path.join(seq_dir_base, base_name)
        
    if not os.path.exists(img_folder) or not os.path.exists(anno_path):
        return {"status": "error", "message": f"Missing files for {anno_name}"}
        
    # Find exact frame files
    all_imgs = sorted([f for f in os.listdir(img_folder) if f.endswith('.jpg')])
    total_frames = len(all_imgs)
    
    if total_frames == 0:
        return {"status": "error", "message": f"No images found in {img_folder}"}

    # Probe image dimensions from first readable frame
    probe_idx = max(0, min(total_frames - 1, start_frame - 1))
    probe_img = cv2.imread(os.path.join(img_folder, all_imgs[probe_idx]))
    if probe_img is None:
        probe_img = cv2.imread(os.path.join(img_folder, all_imgs[0]))
    if probe_img is None:
        return {"status": "error", "message": f"Could not read sample frame in {img_folder}"}
    frame_h, frame_w = probe_img.shape[:2]
        
    try:
        bboxes = []
        absent = []
        with open(anno_path, "r") as f:
            for line in f:
                if "NaN" in line:
                    absent.append(1)
                    bboxes.append([0, 0, 0, 0])
                else:
                    absent.append(0)
                    bboxes.append([int(float(x)) for x in line.strip().split(',')[:4]])
                    
        attributes = []
        if os.path.exists(att_path):
            with open(att_path, "r") as f:
                parts = f.read().strip().split(',')
                attributes = [int(x) for x in parts if x.strip().isdigit()]
                
    except Exception as e:
        return {"status": "error", "message": f"Error reading annotations for {anno_name}: {e}"}

    pp_cfg = pp_cfg or get_preprocess_cfg()
    min_valid = max(1, int(pp_cfg.get("min_valid_frames", 4)))

    max_ann = max(0, total_frames - (start_frame - 1))
    n_seq = min(len(bboxes), len(absent), max_ann)
    bboxes_seq = bboxes[:n_seq]
    absent_seq = absent[:n_seq]

    eff_absent, filter_stats = build_effective_absent(
        bboxes_seq, absent_seq, frame_w, frame_h, pp_cfg
    )
    events = extract_clean_events(
        eff_absent,
        absent_seq,
        frame_stride,
        num_before_frames,
        num_after_frames,
        pp_cfg,
    )

    if not events:
        return {
            "status": "skipped",
            "message": f"No valid disappearance in {anno_name}",
            "seq_name": anno_name,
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

        event_out_dir = os.path.join(output_base, split, f"{anno_name}_event_{event_idx}")
        before_dir = os.path.join(event_out_dir, "before")
        after_dir = os.path.join(event_out_dir, "after")
        os.makedirs(before_dir, exist_ok=True)
        os.makedirs(after_dir, exist_ok=True)

        before_frames_files = []
        after_frames_files = []

        for frame_idx in needed_frames:
            img_idx = start_frame - 1 + frame_idx
            if img_idx < 0 or img_idx >= total_frames:
                continue
            img_path = os.path.join(img_folder, all_imgs[img_idx])
            frame = cv2.imread(img_path)
            if frame is None:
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
                "sequence_id": anno_name,
                "event_index": event_idx,
                "identity_id": None,
                "gallery_frames": before_frames_files,
                "query_frames": after_frames_files,
                "gallery_dir": f"{anno_name}_event_{event_idx}/before",
                "query_dir": f"{anno_name}_event_{event_idx}/after",
                "disappearance_duration_frames": ev["duration"],
                "event_source": ev["event_source"],
                "language_description": "",
                "attributes": attributes
            })
        else:
            shutil.rmtree(event_out_dir, ignore_errors=True)

    return {
        "status": "success",
        "seq_name": anno_name,
        "pairs": pairs,
        "filter_stats": filter_stats,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--uav123-data-dir", default="./data/UAV123")
    parser.add_argument("--processed-dir", default="./processed")
    parser.add_argument("--config", type=str, default=None, help="Path to yaml config (overrides args)")
    
    # Fallback default args if config not provided
    parser.add_argument("--num-before-frames", type=int, default=16)
    parser.add_argument("--num-after-frames", type=int, default=16)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--bbox-padding", type=float, default=0.2)
    parser.add_argument("--crop-size", type=int, default=DEFAULT_PREPROCESS_CFG["crop_size"])
    parser.add_argument("--num-workers", type=int, default=8)
    
    args = parser.parse_args()

    pp_cfg = get_preprocess_cfg({"crop_size": args.crop_size, "bbox_padding": args.bbox_padding})
    if args.config and os.path.exists(args.config):
        with open(args.config, "r") as f:
            cfg = yaml.safe_load(f)
        if "data_pipeline" in cfg:
            dp = cfg["data_pipeline"]
            args.uav123_data_dir = dp.get("uav123_dir", args.uav123_data_dir)
            args.processed_dir = dp.get("output_dir", args.processed_dir)
            args.num_before_frames = dp.get("num_before_frames", args.num_before_frames)
            args.num_after_frames = dp.get("num_after_frames", args.num_after_frames)
            args.frame_stride = dp.get("frame_stride", args.frame_stride)
            args.num_workers = dp.get("num_workers", args.num_workers)
            pp_cfg = get_preprocess_cfg(dp)

    print(
        f"[process_uav123_pipeline] stride={args.frame_stride} | before={args.num_before_frames} "
        f"| after={args.num_after_frames} | crop_size={pp_cfg['crop_size']} "
        f"| resize_mode={pp_cfg['resize_mode']} | area_ratio=[{pp_cfg['min_area_ratio']}, {pp_cfg['max_area_ratio']}] "
        f"| min_px2={pp_cfg['min_bbox_area_px']}"
    )

    uav123_data_dir = args.uav123_data_dir
    processed_dir = args.processed_dir
    os.makedirs(os.path.join(processed_dir, "train"), exist_ok=True)
    os.makedirs(os.path.join(processed_dir, "test"), exist_ok=True)
    
    query_train_json = os.path.join(processed_dir, "query_train.json")
    gallery_train_json = os.path.join(processed_dir, "gallery_train.json")
    query_test_json = os.path.join(processed_dir, "query_test.json")
    gallery_test_json = os.path.join(processed_dir, "gallery_test.json")
    
    print(f"Loading existing JSON files...")
    if os.path.exists(query_train_json):
        with open(query_train_json, "r") as f:
            existing_query_train = json.load(f)
    else:
        existing_query_train = []
        
    if os.path.exists(gallery_train_json):
        with open(gallery_train_json, "r") as f:
            existing_gallery_train = json.load(f)
    else:
        existing_gallery_train = []

    if os.path.exists(query_test_json):
        with open(query_test_json, "r") as f:
            existing_query_test = json.load(f)
    else:
        existing_query_test = []
        
    if os.path.exists(gallery_test_json):
        with open(gallery_test_json, "r") as f:
            existing_gallery_test = json.load(f)
    else:
        existing_gallery_test = []
        
    anno_dir = os.path.join(uav123_data_dir, "anno", "UAV123")
    seqs = sorted([f[:-4] for f in os.listdir(anno_dir) if f.endswith('.txt')])
    
    # Lọc bỏ các dữ liệu UAV123 cũ (nếu có) trong JSON để tránh bị duplicate khi chạy lại
    existing_query_train = [p for p in existing_query_train if p["sequence_id"] not in seqs]
    existing_gallery_train = [p for p in existing_gallery_train if p["sequence_id"] not in seqs]
    existing_query_test = [p for p in existing_query_test if p["sequence_id"] not in seqs]
    existing_gallery_test = [p for p in existing_gallery_test if p["sequence_id"] not in seqs]

    all_existing_pids = [p["identity_id"] for p in existing_query_train + existing_query_test if p["identity_id"] is not None]
    max_id = max(all_existing_pids) if all_existing_pids else -1
    print(f"Current maximum identity_id: {max_id}")
    
    anno_dir = os.path.join(uav123_data_dir, "anno", "UAV123")
    seqs = sorted([f[:-4] for f in os.listdir(anno_dir) if f.endswith('.txt')])
    
    import hashlib
    import re
    
    start_frames = {}
    config_path = os.path.join(uav123_data_dir, 'configSeqs.m')
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            content = f.read()
            matches = re.finditer(r"struct\('name','([^']+)'.*?'startFrame',(\d+)", content)
            for m in matches:
                start_frames[m.group(1)] = int(m.group(2))
                
    tasks = []
    
    for anno_name in seqs:
        start_frame = start_frames.get(anno_name, 1)
        # Deterministic split: 80% train, 20% test
        # Group by base name (e.g., group1) so sub-sequences (group1_1, group1_2) fall into the same split
        base_name = anno_name.rsplit('_', 1)[0]
        hash_val = int(hashlib.md5(base_name.encode()).hexdigest(), 16)
        out_split = "test" if hash_val % 5 == 0 else "train"
        
        tasks.append((
            anno_name,
            uav123_data_dir,
            processed_dir,
            out_split,
            start_frame,
            args.num_before_frames,
            args.num_after_frames,
            args.frame_stride,
            pp_cfg,
        ))
            
    new_train_pairs = []
    new_test_pairs = []
    agg_filter = defaultdict(int)
    agg_sources = defaultdict(int)
    
    print(f"Start processing {len(tasks)} sequences...")
    
    # We map futures to their out_split so we know where to append results
    with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        future_to_split = {executor.submit(process_sequence, *task): task[3] for task in tasks}
        for future in tqdm(as_completed(future_to_split), total=len(tasks), desc="Processing UAV123"):
            out_split = future_to_split[future]
            res = future.result()
            for fk, fv in (res.get("filter_stats") or {}).items():
                agg_filter[fk] += fv
            if res["status"] == "success" and res["pairs"]:
                for p in res["pairs"]:
                    agg_sources[p.get("event_source", "gt_absent")] += 1
                if out_split == "train":
                    new_train_pairs.extend(res["pairs"])
                else:
                    new_test_pairs.extend(res["pairs"])
                
    unique_new_seqs = set()
    for p in new_train_pairs + new_test_pairs:
        unique_new_seqs.add(p["sequence_id"])
        
    seq_to_id = {seq: max_id + 1 + i for i, seq in enumerate(sorted(list(unique_new_seqs)))}
    
    for p in new_train_pairs:
        p["identity_id"] = seq_to_id[p["sequence_id"]]
        existing_gallery_train.append({
            "sequence_id": p["sequence_id"],
            "event_index": p["event_index"],
            "identity_id": p["identity_id"],
            "frames": p["gallery_frames"],
            "frame_dir": p["gallery_dir"]
        })
        existing_query_train.append({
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
        
    for p in new_test_pairs:
        p["identity_id"] = seq_to_id[p["sequence_id"]]
        existing_gallery_test.append({
            "sequence_id": p["sequence_id"],
            "event_index": p["event_index"],
            "identity_id": p["identity_id"],
            "frames": p["gallery_frames"],
            "frame_dir": p["gallery_dir"]
        })
        existing_query_test.append({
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
        
    print("Writing updated JSON files...")
    with open(query_train_json, "w") as f:
        json.dump(existing_query_train, f, indent=4)
    with open(gallery_train_json, "w") as f:
        json.dump(existing_gallery_train, f, indent=4)
    with open(query_test_json, "w") as f:
        json.dump(existing_query_test, f, indent=4)
    with open(gallery_test_json, "w") as f:
        json.dump(existing_gallery_test, f, indent=4)
        
    print(f"DONE! Added {len(new_train_pairs)} pairs to UAV123 train and {len(new_test_pairs)} pairs to UAV123 test.")
    print(f"UAV123 Event Sources: {dict(agg_sources)} | Frame Filter: {dict(agg_filter)}")

if __name__ == "__main__":
    main()
