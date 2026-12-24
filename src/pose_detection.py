"""Phase 4: Modular human pose detection module using MediaPipe Pose Landmarker.

Built for MediaPipe >= 1.5 (`mediapipe.tasks.python.vision.PoseLandmarker`).
Reads extracted video frames (Phase 3 output), detects 33 human body landmarks
with `(x, y, z, visibility, presence)` (plus metric world landmarks when available),
handles frames with no detected person cleanly, saves JSON + NumPy (`.npz`) outputs,
and renders landmark visualizations.

Usage:
    .venv\\Scripts\\python.exe src\\pose_detection.py --dataset both --visualize
    .venv\\Scripts\\python.exe src\\pose_detection.py --dataset ucf101 --max-videos 5 --visualize
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import logging
import math
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np
import yaml
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

LOGGER = logging.getLogger("pose_detection")

NUM_LANDMARKS = 33
LANDMARK_NAMES: Tuple[str, ...] = tuple(lm.name.lower() for lm in vision.PoseLandmark)
POSE_CONNECTIONS: Tuple[Tuple[int, int], ...] = tuple(
    (int(c.start), int(c.end)) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS
)

MODEL_URLS: Dict[str, str] = {
    "lite": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    ),
    "full": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
    ),
    "heavy": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
    ),
}

SUMMARY_COLUMNS: Tuple[str, ...] = (
    "dataset",
    "class_label",
    "video_stem",
    "frame_count",
    "detected_count",
    "undetected_count",
    "detection_rate",
    "mean_visibility",
    "npz_path",
    "json_path",
    "viz_grid_path",
    "status",
    "error_message",
)


@dataclasses.dataclass
class PoseFrameResult:
    """Detected pose landmarks for a single video frame."""

    frame_index: int
    frame_name: str
    frame_path: str
    detected: bool
    # Shape: (33, 5) -> [x, y, z, visibility, presence]
    landmarks: np.ndarray
    world_landmarks: np.ndarray

    def to_json_dict(self) -> Dict[str, object]:
        if not self.detected:
            return {
                "frame_index": self.frame_index,
                "frame_name": self.frame_name,
                "detected": False,
                "landmarks": [],
            }
        items = []
        for idx, name in enumerate(LANDMARK_NAMES):
            x, y, z, vis, pres = self.landmarks[idx].tolist()
            wx, wy, wz, _, _ = self.world_landmarks[idx].tolist()
            items.append(
                {
                    "id": idx,
                    "name": name,
                    "x": round(x, 6),
                    "y": round(y, 6),
                    "z": round(z, 6),
                    "visibility": round(vis, 6),
                    "presence": round(pres, 6),
                    "world_x": round(wx, 6),
                    "world_y": round(wy, 6),
                    "world_z": round(wz, 6),
                }
            )
        return {
            "frame_index": self.frame_index,
            "frame_name": self.frame_name,
            "detected": True,
            "landmarks": items,
        }


@dataclasses.dataclass
class PoseSequenceSummary:
    """Summary metadata for a processed video frame sequence."""

    dataset: str
    class_label: str
    video_stem: str
    frame_count: int = 0
    detected_count: int = 0
    undetected_count: int = 0
    detection_rate: float = 0.0
    mean_visibility: float = 0.0
    npz_path: str = ""
    json_path: str = ""
    viz_grid_path: str = ""
    status: str = "ok"
    error_message: str = ""

    def to_dict(self) -> Dict[str, object]:
        return dataclasses.asdict(self)


def setup_logging(log_file: Optional[Path] = None, level: int = logging.INFO) -> logging.Logger:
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


def load_config(config_path: str | Path) -> Dict[str, object]:
    with Path(config_path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def ensure_model_file(
    model_path: Path,
    variant: str = "full",
    auto_download: bool = True,
) -> Path:
    """Ensure the MediaPipe PoseLandmarker `.task` file exists locally."""
    if model_path.is_file() and model_path.stat().st_size > 0:
        return model_path

    if not auto_download:
        raise FileNotFoundError(f"MediaPipe pose model not found: {model_path}")

    url = MODEL_URLS.get(variant)
    if not url:
        raise ValueError(f"Unknown model variant '{variant}'. Choose from {list(MODEL_URLS)}.")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Downloading MediaPipe Pose Landmarker (%s) -> %s", variant, model_path)
    urllib.request.urlretrieve(url, model_path)
    return model_path


def letterbox_to_square(bgr_image: np.ndarray, size: int = 224) -> np.ndarray:
    """Resize preserving aspect ratio and pad to `(size, size)` square (no distortion)."""
    h, w = bgr_image.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((size, size, 3), dtype=np.uint8)
    scale = float(size) / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(bgr_image, (new_w, new_h), interpolation=interp)
    canvas = np.zeros((size, size, 3), dtype=bgr_image.dtype)
    y_off = (size - new_h) // 2
    x_off = (size - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return canvas


def _extract_landmark_array(lm_list: Sequence[object]) -> np.ndarray:
    """Convert MediaPipe NormalizedLandmark/Landmark list to `(33, 5)` float32 array."""
    arr = np.zeros((NUM_LANDMARKS, 5), dtype=np.float32)
    for i, lm in enumerate(lm_list[:NUM_LANDMARKS]):
        vis = getattr(lm, "visibility", None)
        pres = getattr(lm, "presence", None)
        arr[i, 0] = float(lm.x)
        arr[i, 1] = float(lm.y)
        arr[i, 2] = float(lm.z)
        arr[i, 3] = float(vis) if vis is not None else 0.0
        arr[i, 4] = float(pres) if pres is not None else 0.0
    return arr


class PoseDetector:
    """Reusable MediaPipe Tasks PoseLandmarker wrapper (IMAGE mode)."""

    def __init__(
        self,
        model_path: str | Path,
        model_variant: str = "full",
        num_poses: int = 1,
        min_pose_detection_confidence: float = 0.4,
        min_pose_presence_confidence: float = 0.4,
        min_tracking_confidence: float = 0.4,
        auto_download: bool = True,
    ) -> None:
        resolved_model = ensure_model_file(
            Path(model_path), variant=model_variant, auto_download=auto_download
        )
        base_options = mp_tasks.BaseOptions(model_asset_path=str(resolved_model))
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_poses=int(num_poses),
            min_pose_detection_confidence=float(min_pose_detection_confidence),
            min_pose_presence_confidence=float(min_pose_presence_confidence),
            min_tracking_confidence=float(min_tracking_confidence),
            output_segmentation_masks=False,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self.model_path = resolved_model

    def detect_image(
        self,
        bgr_image: np.ndarray,
        frame_index: int = 0,
        frame_name: str = "",
        frame_path: str = "",
    ) -> PoseFrameResult:
        """Detect pose landmarks on a single OpenCV BGR image."""
        empty_lms = np.zeros((NUM_LANDMARKS, 5), dtype=np.float32)
        if bgr_image is None or bgr_image.size == 0:
            return PoseFrameResult(
                frame_index=frame_index,
                frame_name=frame_name,
                frame_path=frame_path,
                detected=False,
                landmarks=empty_lms.copy(),
                world_landmarks=empty_lms.copy(),
            )

        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._landmarker.detect(mp_image)

        if not result.pose_landmarks:
            return PoseFrameResult(
                frame_index=frame_index,
                frame_name=frame_name,
                frame_path=frame_path,
                detected=False,
                landmarks=empty_lms.copy(),
                world_landmarks=empty_lms.copy(),
            )

        lms = _extract_landmark_array(result.pose_landmarks[0])
        if result.pose_world_landmarks:
            world_lms = _extract_landmark_array(result.pose_world_landmarks[0])
        else:
            world_lms = empty_lms.copy()

        return PoseFrameResult(
            frame_index=frame_index,
            frame_name=frame_name,
            frame_path=frame_path,
            detected=True,
            landmarks=lms,
            world_landmarks=world_lms,
        )

    def detect_image_multi(
        self,
        bgr_image: np.ndarray,
        frame_index: int = 0,
        frame_name: str = "",
        frame_path: str = "",
    ) -> List[PoseFrameResult]:
        """Detect up to `num_poses` distinct people on one BGR image (never mixes landmarks)."""
        if bgr_image is None or bgr_image.size == 0:
            return []
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._landmarker.detect(mp_image)
        if not result.pose_landmarks:
            return []

        empty_world = np.zeros((NUM_LANDMARKS, 5), dtype=np.float32)
        world_list = result.pose_world_landmarks or []
        people: List[PoseFrameResult] = []
        for pid, lm_list in enumerate(result.pose_landmarks):
            lms = _extract_landmark_array(lm_list)
            w_lms = _extract_landmark_array(world_list[pid]) if pid < len(world_list) else empty_world.copy()
            people.append(
                PoseFrameResult(
                    frame_index=frame_index,
                    frame_name=frame_name,
                    frame_path=frame_path,
                    detected=True,
                    landmarks=lms,
                    world_landmarks=w_lms,
                )
            )
        return people

    def detect_frame_file(self, frame_path: Path, frame_index: int = 0) -> PoseFrameResult:
        """Read an image file with OpenCV and run pose detection."""
        img = cv2.imread(str(frame_path))
        if img is None:
            LOGGER.warning("Unreadable frame image: %s", frame_path)
            empty = np.zeros((NUM_LANDMARKS, 5), dtype=np.float32)
            return PoseFrameResult(
                frame_index=frame_index,
                frame_name=frame_path.name,
                frame_path=str(frame_path),
                detected=False,
                landmarks=empty.copy(),
                world_landmarks=empty.copy(),
            )
        return self.detect_image(
            img, frame_index=frame_index, frame_name=frame_path.name, frame_path=str(frame_path)
        )

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "PoseDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def draw_landmarks_on_image(
    bgr_image: np.ndarray,
    frame_result: PoseFrameResult,
    visibility_threshold: float = 0.3,
    label_text: str = "",
) -> np.ndarray:
    """Return a copy of `bgr_image` with detected skeleton landmarks overlaid."""
    canvas = bgr_image.copy()
    h, w = canvas.shape[:2]

    if not frame_result.detected:
        cv2.rectangle(canvas, (4, 4), (min(w - 4, 195), 28), (0, 0, 140), -1)
        cv2.putText(
            canvas,
            "NO PERSON DETECTED",
            (8, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    else:
        lms = frame_result.landmarks
        pts: List[Tuple[int, int]] = [
            (int(round(lms[i, 0] * w)), int(round(lms[i, 1] * h))) for i in range(NUM_LANDMARKS)
        ]

        # Draw skeleton connections.
        for start, end in POSE_CONNECTIONS:
            if (
                lms[start, 3] >= visibility_threshold
                and lms[end, 3] >= visibility_threshold
                and 0 <= pts[start][0] < w
                and 0 <= pts[start][1] < h
                and 0 <= pts[end][0] < w
                and 0 <= pts[end][1] < h
            ):
                cv2.line(canvas, pts[start], pts[end], (0, 255, 128), 2, cv2.LINE_AA)

        # Draw keypoints colored by visibility (green=high, amber=medium, red=low).
        for i in range(NUM_LANDMARKS):
            vis = float(lms[i, 3])
            px, py = pts[i]
            if not (0 <= px < w and 0 <= py < h):
                continue
            if vis >= 0.7:
                color = (0, 255, 0)
            elif vis >= visibility_threshold:
                color = (0, 200, 255)
            else:
                color = (0, 0, 255)
            cv2.circle(canvas, (px, py), 3, color, -1, cv2.LINE_AA)

    if label_text:
        cv2.rectangle(canvas, (0, h - 22), (w, h), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            label_text[:34],
            (5, h - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _torso_center_2d(landmarks: np.ndarray, min_visibility: float = 0.2) -> Optional[np.ndarray]:
    """Return robust 2D torso center `(x, y)` from hips/shoulders, or None if unavailable."""
    core_ids = (11, 12, 23, 24)
    pts = [landmarks[j, :2] for j in core_ids if landmarks[j, 3] >= min_visibility]
    if not pts:
        pts = [landmarks[j, :2] for j in core_ids if np.any(np.abs(landmarks[j, :2]) > 1e-6)]
    if not pts:
        return None
    return np.mean(np.stack(pts, axis=0), axis=0).astype(np.float32)


def track_two_person_sequences(
    per_frame_detections: Sequence[Sequence[PoseFrameResult]],
    max_match_dist: float = 0.35,
    min_visibility: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Track up to 2 consistent person identities across frames without mixing landmarks.

    Uses minimum-distance torso-center assignment (evaluating both direct and
    swapped pairings on 2-person frames) so Person 0 and Person 1 keep stable IDs.

    Returns:
        `(lms_a, mask_a, lms_b, mask_b, max_persons_detected)`.
    """
    t_len = len(per_frame_detections)
    lms_a = np.zeros((t_len, NUM_LANDMARKS, 5), dtype=np.float32)
    lms_b = np.zeros((t_len, NUM_LANDMARKS, 5), dtype=np.float32)
    mask_a = np.zeros((t_len,), dtype=np.bool_)
    mask_b = np.zeros((t_len,), dtype=np.bool_)
    last_centers: List[Optional[np.ndarray]] = [None, None]
    max_persons = 0

    for t, dets in enumerate(per_frame_detections):
        valid = [d for d in dets if d.detected]
        max_persons = max(max_persons, len(valid))
        if not valid:
            continue

        # Sort candidates left-to-right by torso X for deterministic initialization.
        cand_info: List[Tuple[PoseFrameResult, np.ndarray]] = []
        for d in valid[:2]:
            c = _torso_center_2d(d.landmarks, min_visibility=min_visibility)
            if c is None:
                c = np.array([0.5, 0.5], dtype=np.float32)
            cand_info.append((d, c))
        cand_info.sort(key=lambda item: float(item[1][0]))

        if last_centers[0] is None and last_centers[1] is None:
            lms_a[t], mask_a[t], last_centers[0] = cand_info[0][0].landmarks, True, cand_info[0][1]
            if len(cand_info) >= 2:
                lms_b[t], mask_b[t], last_centers[1] = cand_info[1][0].landmarks, True, cand_info[1][1]
            continue

        if len(cand_info) == 1:
            d0, c0 = cand_info[0]
            dist0 = float(np.linalg.norm(c0 - last_centers[0])) if last_centers[0] is not None else float("inf")
            dist1 = float(np.linalg.norm(c0 - last_centers[1])) if last_centers[1] is not None else float("inf")
            if dist0 <= dist1:
                lms_a[t], mask_a[t], last_centers[0] = d0.landmarks, True, c0
            else:
                lms_b[t], mask_b[t], last_centers[1] = d0.landmarks, True, c0
            continue

        # Two detections available: pick minimum-cost assignment (direct vs swapped).
        (d0, c0), (d1, c1) = cand_info[0], cand_info[1]
        if last_centers[0] is not None and last_centers[1] is not None:
            direct = float(np.linalg.norm(c0 - last_centers[0]) + np.linalg.norm(c1 - last_centers[1]))
            swapped = float(np.linalg.norm(c1 - last_centers[0]) + np.linalg.norm(c0 - last_centers[1]))
            if swapped < direct:
                (d0, c0), (d1, c1) = (d1, c1), (d0, c0)
        elif last_centers[0] is not None:
            if float(np.linalg.norm(c1 - last_centers[0])) < float(np.linalg.norm(c0 - last_centers[0])):
                (d0, c0), (d1, c1) = (d1, c1), (d0, c0)
        elif last_centers[1] is not None:
            if float(np.linalg.norm(c0 - last_centers[1])) < float(np.linalg.norm(c1 - last_centers[1])):
                (d0, c0), (d1, c1) = (d1, c1), (d0, c0)

        lms_a[t], mask_a[t], last_centers[0] = d0.landmarks, True, c0
        lms_b[t], mask_b[t], last_centers[1] = d1.landmarks, True, c1

    return lms_a, mask_a, lms_b, mask_b, max_persons


def save_pose_outputs(
    dataset: str,
    class_label: str,
    video_stem: str,
    frame_results: Sequence[PoseFrameResult],
    poses_root: Path,
) -> Tuple[Path, Path]:
    """Save sequence landmarks as both compressed NumPy (`.npz`) and JSON."""
    out_dir = poses_root / dataset / class_label / video_stem
    out_dir.mkdir(parents=True, exist_ok=True)

    t_len = len(frame_results)
    if t_len > 0:
        landmarks = np.stack([r.landmarks for r in frame_results], axis=0)
        world_landmarks = np.stack([r.world_landmarks for r in frame_results], axis=0)
        detected_mask = np.array([r.detected for r in frame_results], dtype=np.bool_)
        frame_names = np.array([r.frame_name for r in frame_results])
    else:
        landmarks = np.zeros((0, NUM_LANDMARKS, 5), dtype=np.float32)
        world_landmarks = np.zeros((0, NUM_LANDMARKS, 5), dtype=np.float32)
        detected_mask = np.zeros((0,), dtype=np.bool_)
        frame_names = np.array([], dtype=str)

    npz_path = out_dir / "landmarks.npz"
    np.savez_compressed(
        npz_path,
        landmarks=landmarks,
        world_landmarks=world_landmarks,
        detected_mask=detected_mask,
        frame_names=frame_names,
        landmark_names=np.array(LANDMARK_NAMES),
        feature_columns=np.array(["x", "y", "z", "visibility", "presence"]),
    )

    detected_count = int(detected_mask.sum())
    json_payload = {
        "dataset": dataset,
        "class_label": class_label,
        "video_stem": video_stem,
        "num_landmarks": NUM_LANDMARKS,
        "feature_columns": ["x", "y", "z", "visibility", "presence"],
        "frame_count": t_len,
        "detected_count": detected_count,
        "undetected_count": t_len - detected_count,
        "detection_rate": round(detected_count / t_len, 4) if t_len > 0 else 0.0,
        "frames": [r.to_json_dict() for r in frame_results],
    }
    json_path = out_dir / "landmarks.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(json_payload, fh, indent=2)

    return npz_path, json_path


def save_visualization(
    dataset: str,
    class_label: str,
    video_stem: str,
    frame_results: Sequence[PoseFrameResult],
    viz_root: Path,
    visibility_threshold: float = 0.3,
    max_frames: int = 6,
) -> Optional[Path]:
    """Save annotated landmark frames and a side-by-side contact-sheet grid."""
    if not frame_results:
        return None

    out_dir = viz_root / dataset / class_label / video_stem
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.jpg"):
        stale.unlink()

    # Sample evenly across the sequence so contact sheet shows temporal motion.
    if len(frame_results) <= max_frames:
        indices = list(range(len(frame_results)))
    else:
        indices = sorted({int(round(i)) for i in np.linspace(0, len(frame_results) - 1, max_frames)})

    tiles: List[np.ndarray] = []
    for pos, idx in enumerate(indices):
        fr = frame_results[idx]
        img = cv2.imread(fr.frame_path)
        if img is None:
            continue
        status_tag = "OK" if fr.detected else "NONE"
        annotated = draw_landmarks_on_image(
            img,
            fr,
            visibility_threshold=visibility_threshold,
            label_text=f"{class_label} f{fr.frame_index:02d} [{status_tag}]",
        )
        cv2.imwrite(str(out_dir / f"pose_{pos:02d}_f{fr.frame_index:04d}.jpg"), annotated)
        tiles.append(annotated)

    if not tiles:
        return None

    cols = min(3, len(tiles))
    rows = math.ceil(len(tiles) / cols)
    th, tw = tiles[0].shape[:2]
    grid = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    for k, tile in enumerate(tiles):
        r, c = divmod(k, cols)
        resized = tile if tile.shape[:2] == (th, tw) else cv2.resize(tile, (tw, th))
        grid[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = resized

    grid_path = out_dir / "viz_grid.jpg"
    cv2.imwrite(str(grid_path), grid)
    return grid_path


def process_video_frames_dir(
    detector: PoseDetector,
    dataset: str,
    class_label: str,
    frames_dir: Path,
    poses_root: Path,
    viz_root: Optional[Path] = None,
    visibility_threshold: float = 0.3,
    viz_max_frames: int = 6,
) -> PoseSequenceSummary:
    """Run pose detection on all extracted `frame_*.jpg` images in one video folder."""
    video_stem = frames_dir.name
    summary = PoseSequenceSummary(
        dataset=dataset, class_label=class_label, video_stem=video_stem
    )
    frame_files = sorted(frames_dir.glob("frame_*.jpg"))
    if not frame_files:
        summary.status = "error"
        summary.error_message = f"No frame_*.jpg files found in {frames_dir}"
        LOGGER.warning("[%s/%s/%s] %s", dataset, class_label, video_stem, summary.error_message)
        return summary

    try:
        results: List[PoseFrameResult] = [
            detector.detect_frame_file(fp, frame_index=idx) for idx, fp in enumerate(frame_files)
        ]
        npz_path, json_path = save_pose_outputs(
            dataset, class_label, video_stem, results, poses_root
        )
        grid_path: Optional[Path] = None
        if viz_root is not None:
            grid_path = save_visualization(
                dataset,
                class_label,
                video_stem,
                results,
                viz_root,
                visibility_threshold=visibility_threshold,
                max_frames=viz_max_frames,
            )

        detected_count = sum(1 for r in results if r.detected)
        vis_vals = [float(r.landmarks[:, 3].mean()) for r in results if r.detected]
        summary.frame_count = len(results)
        summary.detected_count = detected_count
        summary.undetected_count = len(results) - detected_count
        summary.detection_rate = round(detected_count / len(results), 4)
        summary.mean_visibility = round(float(np.mean(vis_vals)), 4) if vis_vals else 0.0
        summary.npz_path = str(npz_path)
        summary.json_path = str(json_path)
        summary.viz_grid_path = str(grid_path) if grid_path else ""
        LOGGER.info(
            "[%s/%s] %s | frames=%d detected=%d (%.1f%%) mean_vis=%.2f",
            dataset,
            class_label,
            video_stem,
            summary.frame_count,
            summary.detected_count,
            summary.detection_rate * 100.0,
            summary.mean_visibility,
        )
        return summary
    except Exception as exc:  # noqa: BLE001
        summary.status = "error"
        summary.error_message = f"{type(exc).__name__}: {exc}"
        LOGGER.exception("[%s/%s/%s] Pose detection failed: %s", dataset, class_label, video_stem, exc)
        return summary


def discover_extracted_video_dirs(dataset_frames_dir: Path) -> List[Tuple[str, Path]]:
    """Return sorted `(class_label, video_frames_dir)` pairs under `extracted_features/frames/<ds>`."""
    if not dataset_frames_dir.is_dir():
        raise FileNotFoundError(f"Extracted frames directory not found: {dataset_frames_dir}")

    found: List[Tuple[str, Path]] = []
    for cls_dir in sorted(p for p in dataset_frames_dir.iterdir() if p.is_dir()):
        for vid_dir in sorted(p for p in cls_dir.iterdir() if p.is_dir()):
            if any(vid_dir.glob("frame_*.jpg")):
                found.append((cls_dir.name, vid_dir))
    return found


def write_summary_csv(summaries: Sequence[PoseSequenceSummary], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(SUMMARY_COLUMNS))
        writer.writeheader()
        for item in summaries:
            writer.writerow(item.to_dict())
    LOGGER.info("Saved pose manifest (%d rows) -> %s", len(summaries), csv_path)


def process_dataset_poses(
    dataset_name: str,
    config: Dict[str, object],
    project_root: Path,
    max_videos: Optional[int] = None,
    visualize: bool = True,
) -> Tuple[List[PoseSequenceSummary], Path]:
    """Run pose detection on extracted frames for one dataset."""
    outputs_cfg = config["outputs"]  # type: ignore[index]
    pd_cfg = config["pose_detection"]  # type: ignore[index]

    ds_frames_dir = project_root / outputs_cfg["frames_dir"] / dataset_name
    poses_root = project_root / outputs_cfg["poses_dir"]
    viz_root = (project_root / outputs_cfg["pose_viz_dir"]) if visualize else None
    model_path = project_root / pd_cfg["model_path"]

    video_dirs = discover_extracted_video_dirs(ds_frames_dir)
    if max_videos is not None:
        video_dirs = video_dirs[:max_videos]

    LOGGER.info("[%s] Running PoseLandmarker on %d extracted video folders ...", dataset_name, len(video_dirs))
    summaries: List[PoseSequenceSummary] = []

    with PoseDetector(
        model_path=model_path,
        model_variant=str(pd_cfg.get("model_variant", "full")),
        num_poses=int(pd_cfg.get("num_poses", 1)),
        min_pose_detection_confidence=float(pd_cfg.get("min_pose_detection_confidence", 0.4)),
        min_pose_presence_confidence=float(pd_cfg.get("min_pose_presence_confidence", 0.4)),
        min_tracking_confidence=float(pd_cfg.get("min_tracking_confidence", 0.4)),
    ) as detector:
        for class_label, vid_dir in video_dirs:
            summaries.append(
                process_video_frames_dir(
                    detector=detector,
                    dataset=dataset_name,
                    class_label=class_label,
                    frames_dir=vid_dir,
                    poses_root=poses_root,
                    viz_root=viz_root,
                    visibility_threshold=float(pd_cfg.get("visibility_threshold", 0.3)),
                    viz_max_frames=int(pd_cfg.get("viz_max_frames", 6)),
                )
            )

    manifest_path = project_root / outputs_cfg["manifests_dir"] / f"poses_{dataset_name}.csv"
    write_summary_csv(summaries, manifest_path)
    return summaries, manifest_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 4: Detect 33 human pose landmarks on extracted video frames."
    )
    parser.add_argument("--config", default="configs/dataset_paths.yaml")
    parser.add_argument("--dataset", choices=["ucf101", "hmdb51", "both"], default="both")
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--visualize", action="store_true", help="Save overlay frames and contact-sheet grids.")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    project_root = Path(__file__).resolve().parents[1]
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = project_root / cfg_path
    config = load_config(cfg_path)

    log_file = project_root / config["outputs"]["logs_dir"] / "pose_detection.log"  # type: ignore[index]
    setup_logging(log_file=log_file)

    targets = ["ucf101", "hmdb51"] if args.dataset == "both" else [args.dataset]
    for ds in targets:
        process_dataset_poses(
            dataset_name=ds,
            config=config,
            project_root=project_root,
            max_videos=args.max_videos,
            visualize=args.visualize,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
