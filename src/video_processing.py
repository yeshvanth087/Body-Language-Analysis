"""Phase 3: Read-only video preprocessing module for UCF101 and HMDB51.

Original video files and `.rar` archives under `datasets/` are NEVER modified.
Frames are extracted using OpenCV at configurable intervals, resized to a
consistent resolution, organized under:
    <frames_dir>/<dataset>/<class_label>/<video_stem>/frame_000000.jpg

A metadata CSV manifest is written per dataset recording:
    dataset, video_path, class_label, frame_count, extracted_frame_count,
    fps, duration_sec, orig_width, orig_height, out_width, out_height,
    frame_interval, status, error_message, output_dir

Usage:
    .venv\\Scripts\\python.exe src\\video_processing.py --dataset both --max-videos 5
    .venv\\Scripts\\python.exe src\\video_processing.py --dataset ucf101 --max-videos 10 --frame-interval 10
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import yaml

LOGGER = logging.getLogger("video_processing")

CSV_COLUMNS: Tuple[str, ...] = (
    "dataset",
    "video_path",
    "class_label",
    "frame_count",
    "extracted_frame_count",
    "fps",
    "duration_sec",
    "orig_width",
    "orig_height",
    "out_width",
    "out_height",
    "frame_interval",
    "status",
    "error_message",
    "output_dir",
)


@dataclasses.dataclass
class VideoRecord:
    """Metadata and outcome for a single processed video."""

    dataset: str
    video_path: str
    class_label: str
    frame_count: int = 0
    extracted_frame_count: int = 0
    fps: float = 0.0
    duration_sec: float = 0.0
    orig_width: int = 0
    orig_height: int = 0
    out_width: int = 0
    out_height: int = 0
    frame_interval: int = 1
    status: str = "pending"
    error_message: str = ""
    output_dir: str = ""

    def to_dict(self) -> Dict[str, object]:
        return dataclasses.asdict(self)


def get_project_root() -> Path:
    """Return project root directory (`DATA_ROOT` env var overrides default)."""
    env_root = os.environ.get("DATA_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[1]


def load_config(config_path: str | Path) -> Dict[str, object]:
    """Load YAML dataset & preprocessing configuration."""
    cfg_file = Path(config_path)
    if not cfg_file.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_file}")
    with cfg_file.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML configuration structure in {cfg_file}")
    return data


def setup_logging(log_file: Optional[Path] = None, level: int = logging.INFO) -> logging.Logger:
    """Configure console + optional file logging without duplicating handlers."""
    LOGGER.setLevel(level)
    if LOGGER.handlers:
        return LOGGER

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(fmt)
    LOGGER.addHandler(console)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(fmt)
        LOGGER.addHandler(fh)

    return LOGGER


def extract_hmdb51_archives(
    archives_dir: Path,
    dest_dir: Path,
    classes: Sequence[str],
) -> Dict[str, str]:
    """Extract selected HMDB51 `.rar` archives into a separate directory via `tar.exe`.

    Original `.rar` archives are only read, never altered or removed.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, str] = {}

    for cls in classes:
        cls_out = dest_dir / cls
        if cls_out.is_dir() and any(cls_out.glob("*.avi")):
            LOGGER.info("HMDB51 class '%s' already extracted at %s; skipping.", cls, cls_out)
            results[cls] = "already_extracted"
            continue

        archive = archives_dir / f"{cls}.rar"
        if not archive.is_file():
            LOGGER.warning("HMDB51 archive not found: %s", archive)
            results[cls] = "missing_archive"
            continue

        LOGGER.info("Extracting %s -> %s", archive, dest_dir)
        proc = subprocess.run(
            ["tar.exe", "-xf", str(archive), "-C", str(dest_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            LOGGER.error("Failed extracting %s: %s", archive.name, proc.stderr.strip())
            results[cls] = f"error: {proc.stderr.strip()}"
        else:
            results[cls] = "extracted"

    return results


def discover_videos(
    videos_dir: Path,
    extensions: Sequence[str] = (".avi", ".mp4", ".mkv", ".mov"),
    classes: Optional[Sequence[str]] = None,
) -> List[Tuple[Path, str]]:
    """Return sorted list of `(video_path, class_label)` pairs under `videos_dir`."""
    if not videos_dir.is_dir():
        raise FileNotFoundError(f"Video directory does not exist: {videos_dir}")

    ext_set = {e.lower() for e in extensions}
    allowed_classes = set(classes) if classes else None
    found: List[Tuple[Path, str]] = []

    for cls_dir in sorted(p for p in videos_dir.iterdir() if p.is_dir()):
        class_label = cls_dir.name
        if allowed_classes is not None and class_label not in allowed_classes:
            continue
        for video_file in sorted(cls_dir.iterdir()):
            if video_file.is_file() and video_file.suffix.lower() in ext_set:
                found.append((video_file, class_label))

    return found


def sample_videos(
    videos: Sequence[Tuple[Path, str]],
    max_videos: Optional[int],
    seed: int = 42,
) -> List[Tuple[Path, str]]:
    """Deterministically sample videos round-robin across classes for balanced coverage."""
    if max_videos is None or max_videos >= len(videos):
        return list(videos)
    if max_videos <= 0:
        return []

    by_class: Dict[str, List[Tuple[Path, str]]] = {}
    for item in videos:
        by_class.setdefault(item[1], []).append(item)

    class_names = sorted(by_class.keys())
    # Keep selection deterministic using seed offset.
    selected: List[Tuple[Path, str]] = []
    idx = 0
    while len(selected) < max_videos:
        progressed = False
        for cls in class_names:
            items = by_class[cls]
            pick = (idx + seed) % len(items) if items else 0
            if idx < len(items):
                candidate = items[pick]
                if candidate not in selected:
                    selected.append(candidate)
                    progressed = True
                    if len(selected) >= max_videos:
                        break
        if not progressed:
            break
        idx += 1

    return selected


def compute_effective_interval(
    raw_fps: float,
    frame_interval: int,
    target_fps: Optional[float] = None,
) -> int:
    """Resolve frame sampling stride from explicit interval or optional target FPS."""
    if target_fps is not None and target_fps > 0 and raw_fps > 0:
        return max(1, int(round(raw_fps / target_fps)))
    return max(1, int(frame_interval))


def extract_frames_from_video(
    video_path: Path,
    dataset: str,
    class_label: str,
    output_root: Path,
    frame_interval: int = 5,
    target_fps: Optional[float] = None,
    resize_wh: Tuple[int, int] = (224, 224),
    max_frames: Optional[int] = 32,
    jpeg_quality: int = 92,
    clean_existing_frames: bool = True,
) -> VideoRecord:
    """Extract, resize, and save frames from one video (strictly read-only on source).

    Corrupted, missing, or unreadable videos return a `VideoRecord` with `status="error"`
    rather than raising an unhandled exception.
    """
    out_w, out_h = resize_wh
    video_out_dir = output_root / dataset / class_label / video_path.stem

    record = VideoRecord(
        dataset=dataset,
        video_path=str(video_path),
        class_label=class_label,
        out_width=out_w,
        out_height=out_h,
        frame_interval=max(1, int(frame_interval)),
        output_dir=str(video_out_dir),
    )

    if not video_path.is_file():
        record.status = "error"
        record.error_message = "File not found"
        LOGGER.error("[%s/%s] File not found: %s", dataset, class_label, video_path)
        return record

    if video_path.stat().st_size == 0:
        record.status = "error"
        record.error_message = "Zero-byte file"
        LOGGER.error("[%s/%s] Zero-byte video file: %s", dataset, class_label, video_path)
        return record

    cap: Optional[cv2.VideoCapture] = None
    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            record.status = "error"
            record.error_message = "OpenCV failed to open video"
            LOGGER.error("[%s/%s] Cannot open video: %s", dataset, class_label, video_path)
            return record

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        interval = compute_effective_interval(raw_fps, frame_interval, target_fps)
        record.fps = round(raw_fps, 4)
        record.orig_width = orig_w
        record.orig_height = orig_h
        record.frame_interval = interval

        video_out_dir.mkdir(parents=True, exist_ok=True)
        if clean_existing_frames:
            for stale in video_out_dir.glob("frame_*.jpg"):
                stale.unlink()
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]

        read_idx = 0
        saved_count = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                break

            if orig_w == 0 or orig_h == 0:
                orig_h, orig_w = frame.shape[:2]
                record.orig_width = orig_w
                record.orig_height = orig_h

            if read_idx % interval == 0:
                if max_frames is not None and saved_count >= max_frames:
                    # Keep counting remaining frames so frame_count stays accurate?
                    # Stop reading once cap reached to keep sampling fast on long clips.
                    read_idx += 1
                    break
                resized = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                frame_file = video_out_dir / f"frame_{saved_count:06d}.jpg"
                wrote = cv2.imwrite(str(frame_file), resized, encode_params)
                if not wrote:
                    raise OSError(f"cv2.imwrite failed for {frame_file}")
                saved_count += 1

            read_idx += 1

        # Prefer OpenCV reported frame count if we stopped early due to max_frames.
        total_frames = reported_frames if reported_frames >= read_idx else read_idx
        record.frame_count = total_frames
        record.extracted_frame_count = saved_count
        record.duration_sec = round(total_frames / raw_fps, 3) if raw_fps > 0 else 0.0

        if saved_count == 0:
            record.status = "error"
            record.error_message = "No readable frames decoded"
            LOGGER.warning(
                "[%s/%s] No readable frames decoded: %s", dataset, class_label, video_path
            )
            return record

        record.status = "ok"
        LOGGER.info(
            "[%s/%s] %s | raw_frames=%d fps=%.2f interval=%d saved=%d -> %s",
            dataset,
            class_label,
            video_path.name,
            record.frame_count,
            record.fps,
            interval,
            saved_count,
            video_out_dir,
        )
        return record

    except Exception as exc:  # noqa: BLE001
        record.status = "error"
        record.error_message = f"{type(exc).__name__}: {exc}"
        LOGGER.exception(
            "[%s/%s] Error processing %s: %s", dataset, class_label, video_path, exc
        )
        return record
    finally:
        if cap is not None:
            cap.release()


def write_manifest_csv(records: Sequence[VideoRecord], csv_path: Path) -> None:
    """Write video preprocessing metadata manifest to CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for rec in records:
            writer.writerow(rec.to_dict())
    LOGGER.info("Saved manifest (%d rows) -> %s", len(records), csv_path)


def process_dataset(
    dataset_name: str,
    config: Dict[str, object],
    project_root: Path,
    max_videos: Optional[int] = None,
    classes: Optional[Sequence[str]] = None,
    frame_interval: Optional[int] = None,
    target_fps: Optional[float] = None,
    resize_wh: Optional[Tuple[int, int]] = None,
    max_frames: Optional[int] = None,
    extract_hmdb_if_missing: bool = False,
) -> Tuple[List[VideoRecord], Path]:
    """Discover, sample, preprocess videos for one dataset and save its CSV manifest."""
    datasets_cfg = config["datasets"]  # type: ignore[index]
    outputs_cfg = config["outputs"]  # type: ignore[index]
    vp_cfg = config["video_preprocessing"]  # type: ignore[index]

    if dataset_name not in datasets_cfg:
        raise KeyError(f"Dataset '{dataset_name}' not defined in config.")

    ds_cfg = datasets_cfg[dataset_name]
    videos_dir = project_root / ds_cfg["videos_dir"]
    selected_classes = list(classes) if classes else list(ds_cfg.get("initial_classes", []))

    if dataset_name == "hmdb51" and extract_hmdb_if_missing:
        archives_dir = project_root / ds_cfg["archives_dir"]
        if not videos_dir.is_dir() or not any(videos_dir.iterdir()):
            LOGGER.info("Extracting initial HMDB51 class archives into %s ...", videos_dir)
            extract_hmdb51_archives(archives_dir, videos_dir, selected_classes)

    eff_interval = int(frame_interval if frame_interval is not None else vp_cfg["frame_interval"])
    eff_target_fps = target_fps if target_fps is not None else vp_cfg.get("target_fps")
    eff_resize = resize_wh or (int(vp_cfg["resize_width"]), int(vp_cfg["resize_height"]))
    eff_max_frames = max_frames if max_frames is not None else vp_cfg.get("max_frames_per_video")
    eff_jpeg_q = int(vp_cfg.get("jpeg_quality", 92))
    eff_max_videos = (
        max_videos if max_videos is not None else int(vp_cfg.get("sample_videos_per_dataset", 5))
    )
    seed = int(vp_cfg.get("random_seed", 42))

    extensions = ds_cfg.get("video_extensions", [".avi", ".mp4"])
    all_videos = discover_videos(videos_dir, extensions=extensions, classes=selected_classes or None)
    LOGGER.info(
        "[%s] Found %d videos across %d configured classes in %s",
        dataset_name,
        len(all_videos),
        len(selected_classes) if selected_classes else -1,
        videos_dir,
    )

    sampled = sample_videos(all_videos, max_videos=eff_max_videos, seed=seed)
    LOGGER.info("[%s] Processing %d sampled videos ...", dataset_name, len(sampled))

    frames_root = project_root / outputs_cfg["frames_dir"]
    records: List[VideoRecord] = []
    for video_path, class_label in sampled:
        rec = extract_frames_from_video(
            video_path=video_path,
            dataset=dataset_name,
            class_label=class_label,
            output_root=frames_root,
            frame_interval=eff_interval,
            target_fps=eff_target_fps,
            resize_wh=eff_resize,
            max_frames=eff_max_frames,
            jpeg_quality=eff_jpeg_q,
        )
        records.append(rec)

    manifest_path = project_root / outputs_cfg["manifests_dir"] / f"video_frames_{dataset_name}.csv"
    write_manifest_csv(records, manifest_path)

    ok_count = sum(1 for r in records if r.status == "ok")
    err_count = len(records) - ok_count
    LOGGER.info("[%s] Completed: ok=%d, errors=%d", dataset_name, ok_count, err_count)
    return records, manifest_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 3: Extract resized video frames from UCF101 / HMDB51 (read-only)."
    )
    parser.add_argument(
        "--config",
        default="configs/dataset_paths.yaml",
        help="Path to YAML dataset configuration file.",
    )
    parser.add_argument(
        "--dataset",
        choices=["ucf101", "hmdb51", "both"],
        default="both",
        help="Dataset(s) to process.",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=None,
        help="Maximum videos to process per dataset (defaults to config sample size).",
    )
    parser.add_argument(
        "--classes",
        nargs="*",
        default=None,
        help="Optional override list of action class labels.",
    )
    parser.add_argument(
        "--frame-interval",
        type=int,
        default=None,
        help="Extract 1 frame every N frames (overrides config).",
    )
    parser.add_argument(
        "--target-fps",
        type=float,
        default=None,
        help="Optional target sampling FPS (overrides frame-interval).",
    )
    parser.add_argument(
        "--resize",
        type=int,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        default=None,
        help="Output frame resolution WIDTH HEIGHT (overrides config).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Max extracted frames per video (overrides config).",
    )
    parser.add_argument(
        "--extract-hmdb-sample",
        action="store_true",
        help="Extract configured HMDB51 class .rar files into extracted_features/hmdb51_videos/ if missing.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    project_root = get_project_root()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = project_root / cfg_path
    config = load_config(cfg_path)

    log_file = project_root / config["outputs"]["logs_dir"] / "video_processing.log"  # type: ignore[index]
    setup_logging(log_file=log_file)

    targets = ["ucf101", "hmdb51"] if args.dataset == "both" else [args.dataset]
    resize_wh = tuple(args.resize) if args.resize else None

    for ds in targets:
        process_dataset(
            dataset_name=ds,
            config=config,
            project_root=project_root,
            max_videos=args.max_videos,
            classes=args.classes,
            frame_interval=args.frame_interval,
            target_fps=args.target_fps,
            resize_wh=resize_wh,  # type: ignore[arg-type]
            max_frames=args.max_frames,
            extract_hmdb_if_missing=args.extract_hmdb_sample,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
