import os
import json
import shutil
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import cv2
from tqdm import tqdm

from preprocess_crop import (
    get_preprocess_cfg,
    build_effective_absent,
    extract_clean_events,
    crop_and_resize_uav,
)

def process_sequence(
    seq_path,
    output_base,
    split,
    num_before_frames=16,
    num_after_frames=16,
    frame_stride=1,
    pp_cfg=None,
):
    seq_name = os.path.basename(seq_path)
    
    video_path = os.path.join(seq_path, "visible.mp4")
    json_path = os.path.join(seq_path, "visible.json")
    
    if not os.path.exists(video_path) or not os.path.exists(json_path):
        return {"status": "error", "message": f"Missing files in {seq_path}"}
        
    try:
        with open(json_path, "r") as f:
            data = json.load(f)
        exist = data.get("exist", [])
        bboxes = data.get("gt_rect", [])
        
        absent = [1 if e == 0 else 0 for e in exist]
    except Exception as e:
        return {"status": "error", "message": f"Error reading json in {seq_path}: {e}"}

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if total_frames <= 0 or frame_w <= 0 or frame_h <= 0:
        cap.release()
        return {"status": "error", "message": f"Could not read video {video_path}"}

    pp_cfg = pp_cfg or get_preprocess_cfg()
    min_valid = max(1, int(pp_cfg.get("min_valid_frames", 4)))

    n_seq = min(len(absent), len(bboxes), total_frames)
    absent_seq = absent[:n_seq]
    bboxes_seq = bboxes[:n_seq]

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
                "language_description": "",
                "attributes": []
            })
        else:
            shutil.rmtree(event_out_dir, ignore_errors=True)

    cap.release()

    return {
        "status": "success",
        "seq_name": seq_name,
        "pairs": pairs,
        "filter_stats": filter_stats,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgbt-data-dir", default="../Anti-UAV-RGBT")
    parser.add_argument("--processed-dir", default="../UAVAntiUAV/processed")
    parser.add_argument("--num-before-frames", type=int, default=16)
    parser.add_argument("--num-after-frames", type=int, default=16)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    pp_cfg = get_preprocess_cfg()
    import yaml
    if args.config and os.path.exists(args.config):
        with open(args.config, "r") as f:
            cfg = yaml.safe_load(f)
        if "data_pipeline" in cfg:
            dp = cfg["data_pipeline"]
            args.rgbt_data_dir = dp.get("anti_uav_rgbt_dir", args.rgbt_data_dir)
            args.processed_dir = dp.get("output_dir", args.processed_dir)
            args.num_before_frames = dp.get("num_before_frames", args.num_before_frames)
            args.num_after_frames = dp.get("num_after_frames", args.num_after_frames)
            args.frame_stride = dp.get("frame_stride", args.frame_stride)
            args.num_workers = dp.get("num_workers", args.num_workers)
            pp_cfg = get_preprocess_cfg(dp)

    print(
        f"[process_rgbt_pipeline] stride={args.frame_stride} | before={args.num_before_frames} "
        f"| after={args.num_after_frames} | crop_size={pp_cfg['crop_size']} "
        f"| resize_mode={pp_cfg['resize_mode']} | area_ratio=[{pp_cfg['min_area_ratio']}, {pp_cfg['max_area_ratio']}] "
        f"| min_px2={pp_cfg['min_bbox_area_px']}"
    )

    rgbt_data_dir = args.rgbt_data_dir
    processed_dir = args.processed_dir
    os.makedirs(os.path.join(processed_dir, "train"), exist_ok=True)
    os.makedirs(os.path.join(processed_dir, "test"), exist_ok=True)

    query_train_json = os.path.join(processed_dir, "query_train.json")
    gallery_train_json = os.path.join(processed_dir, "gallery_train.json")
    query_test_json = os.path.join(processed_dir, "query_test.json")
    gallery_test_json = os.path.join(processed_dir, "gallery_test.json")

    def _load_json(path):
        if os.path.exists(path):
            with open(path, "r") as f:
                return json.load(f)
        return []

    print("Loading existing JSON files...")
    existing_query_train = _load_json(query_train_json)
    existing_gallery_train = _load_json(gallery_train_json)
    existing_query_test = _load_json(query_test_json)
    existing_gallery_test = _load_json(gallery_test_json)

    splits = {
        "train": ["train", "val"],
        "test": ["test"]
    }

    # Gather all RGBT sequence IDs on disk so re-runs deduplicate cleanly before assigning IDs.
    rgbt_seq_names = set()
    for rgbt_splits in splits.values():
        for rgbt_split in rgbt_splits:
            split_dir = os.path.join(rgbt_data_dir, rgbt_split)
            if os.path.exists(split_dir):
                for d in os.listdir(split_dir):
                    if os.path.isdir(os.path.join(split_dir, d)):
                        rgbt_seq_names.add(d)

    existing_query_train = [p for p in existing_query_train if p["sequence_id"] not in rgbt_seq_names]
    existing_gallery_train = [p for p in existing_gallery_train if p["sequence_id"] not in rgbt_seq_names]
    existing_query_test = [p for p in existing_query_test if p["sequence_id"] not in rgbt_seq_names]
    existing_gallery_test = [p for p in existing_gallery_test if p["sequence_id"] not in rgbt_seq_names]

    all_existing_pids = [p["identity_id"] for p in existing_query_train + existing_query_test if p.get("identity_id") is not None]
    max_id = max(all_existing_pids) if all_existing_pids else -1
    print(f"Current maximum identity_id: {max_id}")

    new_train_pairs = []
    new_test_pairs = []
    agg_filter = defaultdict(int)
    agg_sources = defaultdict(int)

    for out_split, rgbt_splits in splits.items():
        tasks = []
        for rgbt_split in rgbt_splits:
            split_dir = os.path.join(rgbt_data_dir, rgbt_split)
            if not os.path.exists(split_dir):
                continue

            seqs = sorted([d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))])
            for seq_name in seqs:
                seq_path = os.path.join(split_dir, seq_name)
                tasks.append((
                    seq_path,
                    processed_dir,
                    out_split,
                    args.num_before_frames,
                    args.num_after_frames,
                    args.frame_stride,
                    pp_cfg,
                ))

        out_list = new_train_pairs if out_split == "train" else new_test_pairs

        print(f"Start processing {len(tasks)} sequences for {out_split}...")
        with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
            futures = {executor.submit(process_sequence, *task): task for task in tasks}

            for future in tqdm(as_completed(futures), total=len(tasks), desc=f"Processing {out_split}"):
                res = future.result()
                for fk, fv in (res.get("filter_stats") or {}).items():
                    agg_filter[fk] += fv
                if res["status"] == "success" and res["pairs"]:
                    out_list.extend(res["pairs"])
                    for p in res["pairs"]:
                        agg_sources[p.get("event_source", "gt_absent")] += 1

    # Assign unique IDs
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

    print(f"DONE! Added {len(new_train_pairs)} pairs to train and {len(new_test_pairs)} pairs to test.")
    print(f"RGBT Event Sources: {dict(agg_sources)} | Frame Filter: {dict(agg_filter)}")

if __name__ == "__main__":
    main()
