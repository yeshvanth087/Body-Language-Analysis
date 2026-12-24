"""Build manageable, leak-free UCF101 and HMDB51 pose-feature subsets for Phase 6 LSTM.

Reads original videos strictly READ-ONLY, samples frames in memory with OpenCV,
detects 33 MediaPipe landmarks, extracts normalized body movement features via
`src/feature_extraction.py`, and saves compact per-video `.npz` files under:
    extracted_features/lstm_subsets/<dataset>/

Split integrity (zero leakage):
  - HMDB51: Uses official Split 1 (`*_test_split1.txt`: 1=train, 2=test, 0=unused).
  - UCF101: Groups strictly by video group ID `gXX` (`v_<Class>_gXX_cYY.avi`).
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Quiet harmless LiteRT C++ sparsity warnings before importing MediaPipe.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from src import feature_extraction as fe  # noqa: E402
from src import interaction_features as ife  # noqa: E402
from src import pose_detection as pd_mod  # noqa: E402

LOGGER = logging.getLogger("prepare_action_subset")

UCF_GROUP_RE = re.compile(r"^v_(?P<cls>[^_]+)_g(?P<group>\d+)_c(?P<clip>\d+)\.avi$", re.I)

DEFAULT_UCF_CLASSES: Tuple[str, ...] = (
    "BodyWeightSquats",
    "BoxingPunchingBag",
    "Fencing",
    "JumpingJack",
    "JumpRope",
    "Lunges",
    "Punch",
    "PushUps",
    "TaiChi",
    "WalkingWithDog",
)

DEFAULT_HMDB_CLASSES: Tuple[str, ...] = (
    "clap",
    "hug",
    "punch",
    "sit",
    "wave",
)


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _parse_hmdb51_split_file(split_file: Path) -> Dict[str, int]:
    """Return `{video_filename: split_id}` where 1=train, 2=test, 0=unused."""
    mapping: Dict[str, int] = {}
    with split_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) >= 2:
                mapping[parts[0]] = int(parts[-1])
    return mapping


def select_hmdb51_subset(
    videos_dir: Path,
    splits_dir: Path,
    classes: Sequence[str],
    train_per_class: int = 24,
    test_per_class: int = 10,
    split_num: int = 1,
    seed: int = 42,
) -> List[Dict[str, str]]:
    """Select balanced train/test clips from official HMDB51 split file."""
    rng = np.random.default_rng(seed)
    items: List[Dict[str, str]] = []

    for cls in classes:
        cls_dir = videos_dir / cls
        split_file = splits_dir / f"{cls}_test_split{split_num}.txt"
        if not cls_dir.is_dir() or not split_file.is_file():
            raise FileNotFoundError(f"Missing HMDB51 class dir or split file for '{cls}'")
        split_map = _parse_hmdb51_split_file(split_file)

        train_candidates = sorted(
            p for p in cls_dir.glob("*.avi") if split_map.get(p.name) == 1
        )
        test_candidates = sorted(
            p for p in cls_dir.glob("*.avi") if split_map.get(p.name) == 2
        )

        tr_idx = rng.permutation(len(train_candidates))[: min(train_per_class, len(train_candidates))]
        te_idx = rng.permutation(len(test_candidates))[: min(test_per_class, len(test_candidates))]

        for i in sorted(tr_idx.tolist()):
            p = train_candidates[i]
            items.append({
                "dataset": "hmdb51",
                "class_label": cls,
                "video_path": str(p),
                "video_stem": p.stem,
                "group_id": p.stem,  # clip filename
                "split": "train",
                "split_source": f"official_split{split_num}",
            })
        for i in sorted(te_idx.tolist()):
            p = test_candidates[i]
            items.append({
                "dataset": "hmdb51",
                "class_label": cls,
                "video_path": str(p),
                "video_stem": p.stem,
                "group_id": p.stem,
                "split": "test",
                "split_source": f"official_split{split_num}",
            })

    return items


def select_ucf101_subset(
    videos_dir: Path,
    classes: Sequence[str],
    train_groups_per_class: int = 8,
    test_groups_per_class: int = 3,
    clips_per_group: int = 3,
    seed: int = 42,
) -> List[Dict[str, str]]:
    """Select balanced UCF101 clips split STRICTLY by group `gXX` (no same-scene leakage)."""
    rng = np.random.default_rng(seed)
    items: List[Dict[str, str]] = []

    for cls in classes:
        cls_dir = videos_dir / cls
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Missing UCF101 class dir: {cls_dir}")

        groups: Dict[str, List[Path]] = {}
        for p in sorted(cls_dir.glob("*.avi")):
            m = UCF_GROUP_RE.match(p.name)
            gid = f"{cls}_g{m.group('group')}" if m else p.stem
            groups.setdefault(gid, []).append(p)

        g_keys = sorted(groups.keys())
        perm = rng.permutation(len(g_keys))
        shuffled = [g_keys[i] for i in perm]

        test_g = shuffled[:test_groups_per_class]
        train_g = shuffled[test_groups_per_class : test_groups_per_class + train_groups_per_class]

        for split_name, chosen_groups in (("train", train_g), ("test", test_g)):
            for gid in sorted(chosen_groups):
                clips = sorted(groups[gid])[:clips_per_group]
                for p in clips:
                    items.append({
                        "dataset": "ucf101",
                        "class_label": cls,
                        "video_path": str(p),
                        "video_stem": p.stem,
                        "group_id": gid,
                        "split": split_name,
                        "split_source": "grouped_by_gXX",
                    })

    return items


def extract_video_features_in_memory(
    video_path: Path,
    detector: pd_mod.PoseDetector,
    target_frames: int = 24,
    resize_wh: Tuple[int, int] = (224, 224),
    min_visibility: float = 0.3,
    rolling_window: int = 5,
    low_coverage_threshold: float = 0.25,
    letterbox: bool = False,
    with_interactions: bool = False,
) -> Optional[Dict[str, object]]:
    """Sample `target_frames` uniformly across a video, run MediaPipe pose, extract features."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0:
            fps = 25.0
        total_reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # Read frames evenly (or decode sequentially if frame count is unreliable).
        raw_frames: List[np.ndarray] = []
        if total_reported >= target_frames:
            sample_indices = np.linspace(0, total_reported - 1, target_frames, dtype=int)
            idx_set = set(sample_indices.tolist())
            cur = 0
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if cur in idx_set:
                    raw_frames.append(frame)
                cur += 1
            actual_total = max(total_reported, cur)
        else:
            all_f: List[np.ndarray] = []
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                all_f.append(frame)
            actual_total = len(all_f)
            if actual_total == 0:
                return None
            if actual_total <= target_frames:
                raw_frames = all_f
            else:
                pick = np.linspace(0, actual_total - 1, target_frames, dtype=int)
                raw_frames = [all_f[i] for i in pick]

        if not raw_frames:
            return None

        dt_sec = max(1e-3, (actual_total / max(len(raw_frames), 1)) / fps)
        max_persons_detected = 0
        two_person_ratio = 0.0

        if with_interactions:
            per_frame_multi: List[List[pd_mod.PoseFrameResult]] = []
            for idx, frame in enumerate(raw_frames):
                resized = (
                    pd_mod.letterbox_to_square(frame, resize_wh[0])
                    if letterbox
                    else cv2.resize(frame, resize_wh, interpolation=cv2.INTER_AREA)
                )
                per_frame_multi.append(
                    detector.detect_image_multi(resized, frame_index=idx, frame_name=f"f{idx:03d}")
                )
            lms_a, mask_a, lms_b, mask_b, max_persons_detected = pd_mod.track_two_person_sequences(
                per_frame_multi
            )
            # Use primary person (higher detection coverage) for single-body features.
            if int(mask_b.sum()) > int(mask_a.sum()):
                prim_lms, prim_mask = lms_b, mask_b
            else:
                prim_lms, prim_mask = lms_a, mask_a
            landmarks, detected_mask = prim_lms, prim_mask

            feat_res = fe.extract_features_from_sequence(
                landmarks=landmarks,
                detected_mask=detected_mask,
                dt_sec=dt_sec,
                min_visibility=min_visibility,
                rolling_window=rolling_window,
                low_coverage_threshold=low_coverage_threshold,
            )
            inter_df = ife.extract_interaction_features(
                lms_a,
                mask_a,
                lms_b,
                mask_b,
                dt_sec=dt_sec,
                min_visibility=ife.DEFAULT_INTERACTION_MIN_VIS,
                rolling_window=rolling_window,
            )
            two_person_ratio = float(inter_df["two_person_detected"].mean()) if len(inter_df) else 0.0
            merged_df = ife.merge_pose_and_interaction_features(
                feat_res["frame_df"], inter_df  # type: ignore[arg-type]
            )
            seq_features = merged_df.to_numpy(dtype=np.float32)
            feat_names = list(merged_df.columns)
        else:
            frame_results: List[pd_mod.PoseFrameResult] = []
            for idx, frame in enumerate(raw_frames):
                resized = (
                    pd_mod.letterbox_to_square(frame, resize_wh[0])
                    if letterbox
                    else cv2.resize(frame, resize_wh, interpolation=cv2.INTER_AREA)
                )
                frame_results.append(
                    detector.detect_image(resized, frame_index=idx, frame_name=f"f{idx:03d}")
                )

            landmarks = np.stack([r.landmarks for r in frame_results], axis=0)
            detected_mask = np.array([r.detected for r in frame_results], dtype=np.bool_)
            max_persons_detected = int(np.any(detected_mask))

            feat_res = fe.extract_features_from_sequence(
                landmarks=landmarks,
                detected_mask=detected_mask,
                dt_sec=dt_sec,
                min_visibility=min_visibility,
                rolling_window=rolling_window,
                low_coverage_threshold=low_coverage_threshold,
            )
            seq_features = feat_res["sequence_features"]  # type: ignore[assignment]
            feat_names = feat_res["feature_names"]  # type: ignore[assignment]

        return {
            "sequence_features": seq_features,
            "feature_names": feat_names,
            "detected_mask": detected_mask,
            "detection_rate": float(feat_res["detection_rate"]),
            "low_coverage": bool(feat_res["low_coverage"]),
            "max_persons_detected": max_persons_detected,
            "two_person_ratio": two_person_ratio,
            "fps": fps,
            "raw_frame_count": actual_total,
            "sampled_frames": len(raw_frames),
        }
    finally:
        cap.release()


def build_subset_cache(
    dataset_name: str,
    config: Dict[str, object],
    project_root: Path,
    target_frames: int = 24,
    seed: int = 42,
    train_groups_per_class: int = 19,
    test_groups_per_class: int = 6,
    clips_per_group: int = 3,
    train_per_class: int = 70,
    test_per_class: int = 30,
    letterbox: bool = False,
    num_poses: int = 1,
    with_interactions: bool = False,
) -> Path:
    """Build and save leak-free subset feature `.npz` files + manifest CSV."""
    ds_cfg = config["datasets"][dataset_name]  # type: ignore[index]
    pd_cfg = config["pose_detection"]  # type: ignore[index]
    model_path = project_root / pd_cfg["model_path"]

    if dataset_name == "hmdb51":
        items = select_hmdb51_subset(
            videos_dir=project_root / ds_cfg["videos_dir"],
            splits_dir=project_root / ds_cfg["splits_dir"],
            classes=DEFAULT_HMDB_CLASSES,
            train_per_class=train_per_class,
            test_per_class=test_per_class,
            split_num=1,
            seed=seed,
        )
    elif dataset_name == "ucf101":
        items = select_ucf101_subset(
            videos_dir=project_root / ds_cfg["videos_dir"],
            classes=DEFAULT_UCF_CLASSES,
            train_groups_per_class=train_groups_per_class,
            test_groups_per_class=test_groups_per_class,
            clips_per_group=clips_per_group,
            seed=seed,
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    preprocess_mode = "letterbox" if letterbox else "squash"
    effective_poses = max(2, num_poses) if with_interactions else max(1, num_poses)
    out_dir = project_root / "extracted_features" / "lstm_subsets" / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale .npz files from prior class sets so old classes cannot linger.
    for old_npz in out_dir.rglob("*.npz"):
        old_npz.unlink()
    manifest_rows: List[Dict[str, object]] = []

    LOGGER.info(
        "[%s] Extracting pose features for %d videos (preprocess=%s, num_poses=%d, interactions=%s) ...",
        dataset_name, len(items), preprocess_mode, effective_poses, with_interactions,
    )
    ok_count = 0
    zero_det_count = 0

    with pd_mod.PoseDetector(
        model_path=model_path,
        model_variant=str(pd_cfg.get("model_variant", "full")),
        num_poses=effective_poses,
        min_pose_detection_confidence=float(pd_cfg.get("min_pose_detection_confidence", 0.4)),
        min_pose_presence_confidence=float(pd_cfg.get("min_pose_presence_confidence", 0.4)),
        min_tracking_confidence=float(pd_cfg.get("min_tracking_confidence", 0.4)),
        auto_download=False,
    ) as detector:
        for idx, meta in enumerate(items, start=1):
            vpath = Path(meta["video_path"])
            cls = meta["class_label"]
            res = extract_video_features_in_memory(
                vpath,
                detector=detector,
                target_frames=target_frames,
                letterbox=letterbox,
                with_interactions=with_interactions,
            )
            if res is None:
                LOGGER.warning("[%s] Unreadable video skipped: %s", dataset_name, vpath.name)
                continue

            save_dir = out_dir / cls
            save_dir.mkdir(parents=True, exist_ok=True)
            npz_path = save_dir / f"{meta['video_stem']}.npz"
            np.savez_compressed(
                npz_path,
                sequence_features=res["sequence_features"],
                feature_names=np.array(res["feature_names"]),
                detected_mask=res["detected_mask"],
                detection_rate=np.float32(res["detection_rate"]),
                preprocess_mode=np.array(preprocess_mode),
                with_interactions=np.bool_(with_interactions),
            )
            ok_count += 1
            if float(res["detection_rate"]) == 0.0:
                zero_det_count += 1

            manifest_rows.append({
                **meta,
                "npz_path": str(npz_path),
                "sampled_frames": res["sampled_frames"],
                "raw_frame_count": res["raw_frame_count"],
                "fps": round(float(res["fps"]), 3),
                "detection_rate": round(float(res["detection_rate"]), 4),
                "low_coverage": bool(res["low_coverage"]),
                "max_persons_detected": int(res["max_persons_detected"]),
                "two_person_ratio": round(float(res["two_person_ratio"]), 4),
                "preprocess_mode": preprocess_mode,
                "with_interactions": bool(with_interactions),
            })

            if idx % 50 == 0 or idx == len(items):
                LOGGER.info(
                    "[%s] Progress: %d/%d processed (ok=%d, zero_det=%d)",
                    dataset_name,
                    idx,
                    len(items),
                    ok_count,
                    zero_det_count,
                )

    manifest_path = project_root / "extracted_features" / "manifests" / f"lstm_subset_{dataset_name}.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset", "class_label", "video_path", "video_stem", "group_id",
        "split", "split_source", "npz_path", "sampled_frames",
        "raw_frame_count", "fps", "detection_rate", "low_coverage",
        "max_persons_detected", "two_person_ratio", "preprocess_mode", "with_interactions",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    LOGGER.info("[%s] Saved subset manifest (%d rows) -> %s", dataset_name, len(manifest_rows), manifest_path)
    return manifest_path


def main() -> int:
    _setup_logging()
    parser = argparse.ArgumentParser(description="Build leak-free pose feature subsets for Phase 6 LSTM.")
    parser.add_argument("--dataset", choices=["ucf101", "hmdb51", "both"], default="both")
    parser.add_argument("--target-frames", type=int, default=24)
    parser.add_argument("--train-groups", type=int, default=19)
    parser.add_argument("--test-groups", type=int, default=6)
    parser.add_argument("--clips-per-group", type=int, default=3)
    parser.add_argument("--train-per-class", type=int, default=70)
    parser.add_argument("--test-per-class", type=int, default=30)
    parser.add_argument("--letterbox", action="store_true", help="Preserve aspect ratio by letterboxing to square.")
    parser.add_argument("--num-poses", type=int, default=1)
    parser.add_argument("--with-interactions", action="store_true", help="Extract 2-person tracked interaction features.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = fe.load_config(PROJECT_ROOT / "configs" / "dataset_paths.yaml")
    targets = ["ucf101", "hmdb51"] if args.dataset == "both" else [args.dataset]
    for ds in targets:
        build_subset_cache(
            ds, cfg, PROJECT_ROOT,
            target_frames=args.target_frames,
            seed=args.seed,
            train_groups_per_class=args.train_groups,
            test_groups_per_class=args.test_groups,
            clips_per_group=args.clips_per_group,
            train_per_class=args.train_per_class,
            test_per_class=args.test_per_class,
            letterbox=args.letterbox,
            num_poses=args.num_poses,
            with_interactions=args.with_interactions,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
