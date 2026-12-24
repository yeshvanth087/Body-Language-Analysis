"""Phase 5: Body movement feature extraction from MediaPipe 33-landmark sequences.

Reads `landmarks.npz` produced by Phase 4 (`src/pose_detection.py`), normalizes
body coordinates to reduce camera-distance and translation effects, handles
missing and low-visibility landmarks via masked linear interpolation, and
computes interpretable per-frame and temporal body-language features:

  1. Shoulder angles (left/right + shoulder-line tilt)
  2. Elbow angles (left/right)
  3. Hip angles (left/right) (+ knee angles for posture completeness)
  4. Body inclination (torso lean angle vs vertical, lateral lean, hip tilt)
  5. Head position features (normalized offset, pitch, roll)
  6. Normalized joint distances (wrist-wrist, wrist-nose, hand-opposite-shoulder,
     wrist-hip, elbow-elbow, ankle-ankle, shoulder width)
  7. Frame-to-frame joint displacements (key joints + total body displacement)
  8. Movement velocity (per-joint speeds, signed wrist velocities, mean/max speed)
  9. Temporal movement features (rolling mean/std speed, acceleration, energy,
     plus sequence-level summary statistics)

Outputs per video:
    extracted_features/body_features/<dataset>/<class_label>/<video_stem>/features.npz
    extracted_features/body_features/<dataset>/<class_label>/<video_stem>/features.csv

Outputs per dataset:
    extracted_features/body_features/<dataset>_summary.csv
    extracted_features/manifests/body_features_<dataset>.csv
    results/feature_visualizations/<dataset>/<class_label>/<video_stem>/feature_curves.png
    results/feature_visualizations/<dataset>_comparison.png

Usage:
    .venv\\Scripts\\python.exe src\\feature_extraction.py --dataset both --visualize
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")  # Non-interactive backend safe for Windows CLI/headless runs
import matplotlib.pyplot as plt  # noqa: E402

LOGGER = logging.getLogger("feature_extraction")

# MediaPipe 33-landmark indices.
NOSE = 0
LEFT_EAR = 7
RIGHT_EAR = 8
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

KEY_JOINTS: Tuple[Tuple[str, int], ...] = (
    ("nose", NOSE),
    ("l_shoulder", LEFT_SHOULDER),
    ("r_shoulder", RIGHT_SHOULDER),
    ("l_elbow", LEFT_ELBOW),
    ("r_elbow", RIGHT_ELBOW),
    ("l_wrist", LEFT_WRIST),
    ("r_wrist", RIGHT_WRIST),
    ("l_hip", LEFT_HIP),
    ("r_hip", RIGHT_HIP),
    ("l_knee", LEFT_KNEE),
    ("r_knee", RIGHT_KNEE),
    ("l_ankle", LEFT_ANKLE),
    ("r_ankle", RIGHT_ANKLE),
)

KEY_JOINT_INDICES: Tuple[int, ...] = tuple(idx for _, idx in KEY_JOINTS)

# Subset of continuous summary-level temporal descriptors computed per sequence.
SUMMARY_SIGNAL_COLUMNS: Tuple[str, ...] = (
    "l_shoulder_angle_deg",
    "r_shoulder_angle_deg",
    "l_elbow_angle_deg",
    "r_elbow_angle_deg",
    "l_hip_angle_deg",
    "r_hip_angle_deg",
    "torso_inclination_deg",
    "head_roll_deg",
    "dist_wrist_wrist",
    "dist_l_wrist_nose",
    "dist_r_wrist_nose",
    "dist_ankle_ankle",
    "body_displacement_sum",
    "body_speed_mean",
    "body_speed_max",
    "vel_l_wrist",
    "vel_r_wrist",
)

EPS = 1e-6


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


def _interpolate_series_1d(values: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Linearly interpolate invalid entries; edge-pad ends; zero if all invalid."""
    n = values.shape[0]
    if n == 0 or not np.any(valid_mask):
        return np.zeros(n, dtype=np.float32)
    if np.all(valid_mask):
        return values.astype(np.float32, copy=True)
    idx = np.arange(n, dtype=np.float32)
    valid_idx = idx[valid_mask]
    return np.interp(idx, valid_idx, values[valid_mask]).astype(np.float32)


def clean_and_interpolate_landmarks(
    landmarks: np.ndarray,
    detected_mask: np.ndarray,
    min_visibility: float = 0.3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Handle undetected and low-visibility landmarks via masked linear interpolation.

    Args:
        landmarks: `(T, 33, 5)` array `[x, y, z, visibility, presence]`.
        detected_mask: `(T,)` boolean array indicating person detection per frame.
        min_visibility: Landmarks with visibility below this are treated as missing.

    Returns:
        coords_clean: `(T, 33, 3)` float32, NaN/Inf-free interpolated coordinates.
        joint_valid: `(T, 33)` bool mask before interpolation.
        interp_ratio: `(T,)` float32 fraction of key joints originally valid per frame.
    """
    t_len = landmarks.shape[0]
    if t_len == 0:
        return (
            np.zeros((0, 33, 3), dtype=np.float32),
            np.zeros((0, 33), dtype=np.bool_),
            np.zeros((0,), dtype=np.float32),
        )

    coords_raw = landmarks[:, :, :3].astype(np.float32, copy=True)
    vis = landmarks[:, :, 3].astype(np.float32, copy=False)
    finite_mask = np.all(np.isfinite(coords_raw), axis=-1)
    joint_valid = detected_mask[:, None] & (vis >= min_visibility) & finite_mask

    coords_clean = np.zeros_like(coords_raw, dtype=np.float32)
    for j in range(coords_raw.shape[1]):
        mask_j = joint_valid[:, j]
        for c in range(3):
            coords_clean[:, j, c] = _interpolate_series_1d(coords_raw[:, j, c], mask_j)

    key_valid = joint_valid[:, list(KEY_JOINT_INDICES)]
    interp_ratio = key_valid.mean(axis=1).astype(np.float32)
    return coords_clean, joint_valid, interp_ratio


def normalize_pose_coordinates(
    coords: np.ndarray,
    detected_mask: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Center each frame at mid-hip and scale by sequence median torso length.

    Reduces translation and camera-distance variation while preserving relative
    body proportions and inter-frame motion scale.
    """
    t_len = coords.shape[0]
    if t_len == 0 or not np.any(detected_mask):
        return np.zeros_like(coords, dtype=np.float32), 1.0

    mid_hip = 0.5 * (coords[:, LEFT_HIP, :] + coords[:, RIGHT_HIP, :])
    mid_shoulder = 0.5 * (coords[:, LEFT_SHOULDER, :] + coords[:, RIGHT_SHOULDER, :])

    torso_lens = np.linalg.norm(mid_shoulder[detected_mask] - mid_hip[detected_mask], axis=-1)
    torso_lens = torso_lens[torso_lens > 1e-3]

    if torso_lens.size > 0:
        scale = float(np.median(torso_lens))
    else:
        sh_widths = np.linalg.norm(
            coords[detected_mask, LEFT_SHOULDER, :] - coords[detected_mask, RIGHT_SHOULDER, :],
            axis=-1,
        )
        sh_widths = sh_widths[sh_widths > 1e-3]
        scale = float(np.median(sh_widths)) if sh_widths.size > 0 else 1.0

    centered = coords - mid_hip[:, None, :]
    normalized = (centered / max(scale, EPS)).astype(np.float32)
    normalized = np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)
    return normalized, scale


def _joint_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Vectorized angle ABC (at vertex `b`) in degrees for `(T, 3)` arrays."""
    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba, axis=-1)
    norm_bc = np.linalg.norm(bc, axis=-1)
    denom = norm_ba * norm_bc
    valid = denom > EPS
    cos_ang = np.zeros(a.shape[0], dtype=np.float32)
    cos_ang[valid] = np.clip(
        np.sum(ba[valid] * bc[valid], axis=-1) / denom[valid], -1.0, 1.0
    )
    angles = np.degrees(np.arccos(cos_ang)).astype(np.float32)
    angles[~valid] = 0.0
    return angles


def _vector_angle_to_vertical_deg(vec: np.ndarray) -> np.ndarray:
    """Angle in degrees between 3D vector `(T, 3)` and upward axis `(0, -1, 0)` (image Y is down)."""
    up = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    norms = np.linalg.norm(vec, axis=-1)
    valid = norms > EPS
    cos_ang = np.zeros(vec.shape[0], dtype=np.float32)
    cos_ang[valid] = np.clip((vec[valid] @ up) / norms[valid], -1.0, 1.0)
    ang = np.degrees(np.arccos(cos_ang)).astype(np.float32)
    ang[~valid] = 0.0
    return ang


def _pair_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a - b, axis=-1).astype(np.float32)


def _line_tilt_2d_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Tilt angle of segment `a -> b` in the image XY plane (degrees in [-90, 90])."""
    dx = b[:, 0] - a[:, 0]
    dy = b[:, 1] - a[:, 1]
    deg = np.degrees(np.arctan2(dy, dx)).astype(np.float32)
    # Wrap into [-90, 90] so left-to-right orientation flips don't jump by 180.
    deg = np.where(deg > 90.0, deg - 180.0, deg)
    deg = np.where(deg < -90.0, deg + 180.0, deg)
    return deg


def _rolling_stats(arr: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    """Causal rolling mean and std over 1D sequence `arr`."""
    s = pd.Series(arr, dtype=np.float32)
    w = max(1, int(window))
    r_mean = s.rolling(window=w, min_periods=1).mean().to_numpy(dtype=np.float32)
    r_std = s.rolling(window=w, min_periods=1).std(ddof=0).fillna(0.0).to_numpy(dtype=np.float32)
    return r_mean, r_std


def extract_features_from_sequence(
    landmarks: np.ndarray,
    detected_mask: np.ndarray,
    dt_sec: float = 0.2,
    min_visibility: float = 0.3,
    rolling_window: int = 5,
    low_coverage_threshold: float = 0.4,
) -> Dict[str, object]:
    """Compute all 9 body-movement feature groups from one MediaPipe pose sequence.

    Args:
        landmarks: `(T, 33, 5)` array `[x, y, z, visibility, presence]`.
        detected_mask: `(T,)` bool array.
        dt_sec: Time delta between consecutive extracted frames in seconds.
        min_visibility: Threshold below which a landmark is treated as missing.
        rolling_window: Frame window for temporal rolling mean/std movement stats.
        low_coverage_threshold: Flag video if detection rate < threshold.

    Returns:
        Dictionary containing `frame_df`, `sequence_features`, `feature_names`,
        `summary_dict`, `summary_vector`, `summary_names`, `normalized_coords`,
        `torso_scale`, `detection_rate`, `low_coverage`.
    """
    t_len = landmarks.shape[0]
    safe_dt = max(float(dt_sec), EPS)
    coords_clean, _, valid_key_ratio = clean_and_interpolate_landmarks(
        landmarks, detected_mask, min_visibility=min_visibility
    )
    norm_coords, torso_scale = normalize_pose_coordinates(coords_clean, detected_mask)

    cols: Dict[str, np.ndarray] = {}
    cols["frame_index"] = np.arange(t_len, dtype=np.float32)
    cols["is_detected"] = detected_mask.astype(np.float32)
    cols["valid_key_joint_ratio"] = valid_key_ratio

    mid_shoulder = 0.5 * (norm_coords[:, LEFT_SHOULDER] + norm_coords[:, RIGHT_SHOULDER])
    mid_hip = 0.5 * (norm_coords[:, LEFT_HIP] + norm_coords[:, RIGHT_HIP])
    torso_vec = mid_shoulder - mid_hip

    # 1. Shoulder angles (abduction/flexion + line tilt)
    cols["l_shoulder_angle_deg"] = _joint_angle_deg(
        norm_coords[:, LEFT_ELBOW], norm_coords[:, LEFT_SHOULDER], norm_coords[:, LEFT_HIP]
    )
    cols["r_shoulder_angle_deg"] = _joint_angle_deg(
        norm_coords[:, RIGHT_ELBOW], norm_coords[:, RIGHT_SHOULDER], norm_coords[:, RIGHT_HIP]
    )
    cols["shoulder_tilt_deg"] = _line_tilt_2d_deg(
        norm_coords[:, LEFT_SHOULDER], norm_coords[:, RIGHT_SHOULDER]
    )

    # 2. Elbow angles
    cols["l_elbow_angle_deg"] = _joint_angle_deg(
        norm_coords[:, LEFT_SHOULDER], norm_coords[:, LEFT_ELBOW], norm_coords[:, LEFT_WRIST]
    )
    cols["r_elbow_angle_deg"] = _joint_angle_deg(
        norm_coords[:, RIGHT_SHOULDER], norm_coords[:, RIGHT_ELBOW], norm_coords[:, RIGHT_WRIST]
    )

    # 3. Hip angles (+ knee angles for richer lower-body posture context)
    cols["l_hip_angle_deg"] = _joint_angle_deg(
        norm_coords[:, LEFT_SHOULDER], norm_coords[:, LEFT_HIP], norm_coords[:, LEFT_KNEE]
    )
    cols["r_hip_angle_deg"] = _joint_angle_deg(
        norm_coords[:, RIGHT_SHOULDER], norm_coords[:, RIGHT_HIP], norm_coords[:, RIGHT_KNEE]
    )
    cols["l_knee_angle_deg"] = _joint_angle_deg(
        norm_coords[:, LEFT_HIP], norm_coords[:, LEFT_KNEE], norm_coords[:, LEFT_ANKLE]
    )
    cols["r_knee_angle_deg"] = _joint_angle_deg(
        norm_coords[:, RIGHT_HIP], norm_coords[:, RIGHT_KNEE], norm_coords[:, RIGHT_ANKLE]
    )

    # 4. Body inclination (torso lean vs vertical, lateral lean, forward z lean, hip tilt)
    cols["torso_inclination_deg"] = _vector_angle_to_vertical_deg(torso_vec)
    cols["torso_lateral_lean_deg"] = np.degrees(
        np.arctan2(torso_vec[:, 0], np.maximum(-torso_vec[:, 1], EPS))
    ).astype(np.float32)
    cols["torso_forward_lean_deg"] = np.degrees(
        np.arctan2(torso_vec[:, 2], np.maximum(-torso_vec[:, 1], EPS))
    ).astype(np.float32)
    cols["hip_tilt_deg"] = _line_tilt_2d_deg(
        norm_coords[:, LEFT_HIP], norm_coords[:, RIGHT_HIP]
    )

    # 5. Head position features (relative to mid_shoulder + ear roll)
    head_rel = norm_coords[:, NOSE] - mid_shoulder
    cols["head_rel_x"] = head_rel[:, 0]
    cols["head_rel_y"] = head_rel[:, 1]
    cols["head_rel_z"] = head_rel[:, 2]
    cols["head_pitch_deg"] = _vector_angle_to_vertical_deg(head_rel)
    cols["head_roll_deg"] = _line_tilt_2d_deg(
        norm_coords[:, LEFT_EAR], norm_coords[:, RIGHT_EAR]
    )

    # 6. Normalized joint distances
    cols["dist_shoulder_width"] = _pair_distance(
        norm_coords[:, LEFT_SHOULDER], norm_coords[:, RIGHT_SHOULDER]
    )
    cols["dist_wrist_wrist"] = _pair_distance(
        norm_coords[:, LEFT_WRIST], norm_coords[:, RIGHT_WRIST]
    )
    cols["dist_elbow_elbow"] = _pair_distance(
        norm_coords[:, LEFT_ELBOW], norm_coords[:, RIGHT_ELBOW]
    )
    cols["dist_ankle_ankle"] = _pair_distance(
        norm_coords[:, LEFT_ANKLE], norm_coords[:, RIGHT_ANKLE]
    )
    cols["dist_l_wrist_nose"] = _pair_distance(norm_coords[:, LEFT_WRIST], norm_coords[:, NOSE])
    cols["dist_r_wrist_nose"] = _pair_distance(norm_coords[:, RIGHT_WRIST], norm_coords[:, NOSE])
    cols["dist_l_wrist_r_shoulder"] = _pair_distance(
        norm_coords[:, LEFT_WRIST], norm_coords[:, RIGHT_SHOULDER]
    )
    cols["dist_r_wrist_l_shoulder"] = _pair_distance(
        norm_coords[:, RIGHT_WRIST], norm_coords[:, LEFT_SHOULDER]
    )
    cols["dist_l_wrist_l_hip"] = _pair_distance(
        norm_coords[:, LEFT_WRIST], norm_coords[:, LEFT_HIP]
    )
    cols["dist_r_wrist_r_hip"] = _pair_distance(
        norm_coords[:, RIGHT_WRIST], norm_coords[:, RIGHT_HIP]
    )

    # 7. Joint displacement between consecutive frames (normalized units)
    disp_matrix: List[np.ndarray] = []
    for name, j_idx in KEY_JOINTS:
        disp = np.zeros(t_len, dtype=np.float32)
        if t_len > 1:
            diff = norm_coords[1:, j_idx, :] - norm_coords[:-1, j_idx, :]
            disp[1:] = np.linalg.norm(diff, axis=-1).astype(np.float32)
        cols[f"disp_{name}"] = disp
        disp_matrix.append(disp)

    disp_arr = np.stack(disp_matrix, axis=1) if disp_matrix else np.zeros((t_len, 1), dtype=np.float32)
    cols["body_displacement_sum"] = disp_arr.sum(axis=1).astype(np.float32)
    cols["body_displacement_mean"] = disp_arr.mean(axis=1).astype(np.float32)

    # 8. Movement velocity (normalized units / second)
    vel_matrix: List[np.ndarray] = []
    for name, j_idx in KEY_JOINTS:
        speed = cols[f"disp_{name}"] / safe_dt
        cols[f"vel_{name}"] = speed.astype(np.float32)
        vel_matrix.append(speed)

    vel_arr = np.stack(vel_matrix, axis=1) if vel_matrix else np.zeros((t_len, 1), dtype=np.float32)
    cols["body_speed_mean"] = vel_arr.mean(axis=1).astype(np.float32)
    cols["body_speed_max"] = vel_arr.max(axis=1).astype(np.float32)

    # Signed wrist vertical & horizontal velocity (great discriminator for wave/punch/squat)
    for tag, j_idx in (("l_wrist", LEFT_WRIST), ("r_wrist", RIGHT_WRIST)):
        vx = np.zeros(t_len, dtype=np.float32)
        vy = np.zeros(t_len, dtype=np.float32)
        if t_len > 1:
            delta = (norm_coords[1:, j_idx, :] - norm_coords[:-1, j_idx, :]) / safe_dt
            vx[1:] = delta[:, 0]
            vy[1:] = delta[:, 1]
        cols[f"vx_{tag}"] = vx
        cols[f"vy_{tag}"] = vy

    # 9. Temporal movement features (rolling stats, acceleration, motion energy)
    r_mean, r_std = _rolling_stats(cols["body_speed_mean"], window=rolling_window)
    cols["temp_speed_roll_mean"] = r_mean
    cols["temp_speed_roll_std"] = r_std

    accel = np.zeros(t_len, dtype=np.float32)
    if t_len > 1:
        accel[1:] = (cols["body_speed_mean"][1:] - cols["body_speed_mean"][:-1]) / safe_dt
    cols["temp_body_accel"] = accel
    cols["temp_motion_energy"] = (cols["body_speed_mean"] ** 2).astype(np.float32)
    cols["temp_cum_displacement"] = np.cumsum(cols["body_displacement_sum"]).astype(np.float32)

    # Enforce finite values everywhere.
    frame_df = pd.DataFrame(cols).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    feature_names = list(frame_df.columns)
    sequence_features = frame_df.to_numpy(dtype=np.float32)

    # Sequence-level temporal summary vector.
    summary_dict: Dict[str, float] = {}
    det_rate = float(detected_mask.mean()) if t_len > 0 else 0.0
    summary_dict["frame_count"] = float(t_len)
    summary_dict["detected_count"] = float(detected_mask.sum()) if t_len > 0 else 0.0
    summary_dict["detection_rate"] = round(det_rate, 4)
    summary_dict["torso_scale_raw"] = round(float(torso_scale), 5)
    summary_dict["dt_sec"] = round(safe_dt, 5)
    summary_dict["motion_energy_rms"] = float(np.sqrt(np.mean(cols["temp_motion_energy"]))) if t_len > 0 else 0.0
    if t_len > 0:
        med_speed = float(np.median(cols["body_speed_mean"]))
        summary_dict["active_motion_ratio"] = float(
            np.mean(cols["body_speed_mean"] > max(0.05, med_speed))
        )
    else:
        summary_dict["active_motion_ratio"] = 0.0

    for col in SUMMARY_SIGNAL_COLUMNS:
        vals = frame_df[col].to_numpy(dtype=np.float32)
        if vals.size == 0:
            summary_dict[f"{col}_mean"] = 0.0
            summary_dict[f"{col}_std"] = 0.0
            summary_dict[f"{col}_min"] = 0.0
            summary_dict[f"{col}_max"] = 0.0
            summary_dict[f"{col}_range"] = 0.0
        else:
            mn, mx = float(np.min(vals)), float(np.max(vals))
            summary_dict[f"{col}_mean"] = float(np.mean(vals))
            summary_dict[f"{col}_std"] = float(np.std(vals))
            summary_dict[f"{col}_min"] = mn
            summary_dict[f"{col}_max"] = mx
            summary_dict[f"{col}_range"] = mx - mn

    summary_names = list(summary_dict.keys())
    summary_vector = np.array([summary_dict[k] for k in summary_names], dtype=np.float32)
    summary_vector = np.nan_to_num(summary_vector, nan=0.0, posinf=0.0, neginf=0.0)

    return {
        "frame_df": frame_df,
        "sequence_features": sequence_features,
        "feature_names": feature_names,
        "summary_dict": summary_dict,
        "summary_vector": summary_vector,
        "summary_names": summary_names,
        "normalized_coords": norm_coords,
        "torso_scale": torso_scale,
        "detection_rate": det_rate,
        "low_coverage": det_rate < low_coverage_threshold,
    }


def _load_video_dt_lookup(video_manifest_path: Path, default_fps: float, default_interval: int) -> Dict[str, float]:
    """Build `{video_stem: dt_sec}` lookup from Phase 3 video manifest CSV."""
    lookup: Dict[str, float] = {}
    if not video_manifest_path.is_file():
        return lookup
    with video_manifest_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            stem = Path(row["video_path"]).stem
            fps = float(row.get("fps") or default_fps or 25.0)
            interval = max(1, int(float(row.get("frame_interval") or default_interval)))
            if fps <= 0:
                fps = default_fps
            lookup[stem] = interval / fps
    return lookup


def plot_video_feature_curves(
    frame_df: pd.DataFrame,
    detected_mask: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    """Create 2x2 verification plot of extracted angles, distances, velocity & energy."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t = frame_df["frame_index"].to_numpy()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    def shade_undetected(ax: plt.Axes) -> None:
        if detected_mask.size == 0 or np.all(detected_mask):
            return
        for idx in np.where(~detected_mask)[0]:
            ax.axvspan(idx - 0.5, idx + 0.5, color="#dddddd", alpha=0.8, zorder=0)

    # Panel 1: Shoulder & Elbow angles
    ax = axes[0, 0]
    shade_undetected(ax)
    ax.plot(t, frame_df["l_shoulder_angle_deg"], label="L Shoulder", linewidth=1.6)
    ax.plot(t, frame_df["r_shoulder_angle_deg"], label="R Shoulder", linewidth=1.6)
    ax.plot(t, frame_df["l_elbow_angle_deg"], "--", label="L Elbow", linewidth=1.4)
    ax.plot(t, frame_df["r_elbow_angle_deg"], "--", label="R Elbow", linewidth=1.4)
    ax.set_ylabel("Degrees")
    ax.set_title("Shoulder & Elbow Angles")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)

    # Panel 2: Hip angle & Body inclination
    ax = axes[0, 1]
    shade_undetected(ax)
    ax.plot(t, frame_df["l_hip_angle_deg"], label="L Hip", linewidth=1.6)
    ax.plot(t, frame_df["r_hip_angle_deg"], label="R Hip", linewidth=1.6)
    ax.plot(t, frame_df["torso_inclination_deg"], label="Torso Inclination", linewidth=1.6)
    ax.plot(t, frame_df["head_roll_deg"], ":", label="Head Roll", linewidth=1.4)
    ax.set_ylabel("Degrees")
    ax.set_title("Hip Angles, Inclination & Head Roll")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)

    # Panel 3: Normalized joint distances
    ax = axes[1, 0]
    shade_undetected(ax)
    ax.plot(t, frame_df["dist_wrist_wrist"], label="Wrist–Wrist", linewidth=1.6)
    ax.plot(t, frame_df["dist_l_wrist_nose"], label="L Wrist–Nose", linewidth=1.5)
    ax.plot(t, frame_df["dist_r_wrist_nose"], label="R Wrist–Nose", linewidth=1.5)
    ax.plot(t, frame_df["dist_ankle_ankle"], "--", label="Ankle–Ankle", linewidth=1.4)
    ax.set_xlabel("Extracted Frame Index")
    ax.set_ylabel("Torso-Normalized Distance")
    ax.set_title("Normalized Joint Distances")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)

    # Panel 4: Movement velocity & rolling temporal energy
    ax = axes[1, 1]
    shade_undetected(ax)
    ax.plot(t, frame_df["body_speed_mean"], label="Body Speed (Mean)", linewidth=1.6)
    ax.plot(t, frame_df["temp_speed_roll_mean"], label="Rolling Speed Mean", linewidth=1.8)
    ax.plot(t, frame_df["vel_l_wrist"], alpha=0.75, label="L Wrist Speed", linewidth=1.2)
    ax.plot(t, frame_df["vel_r_wrist"], alpha=0.75, label="R Wrist Speed", linewidth=1.2)
    ax.set_xlabel("Extracted Frame Index")
    ax.set_ylabel("Normalized Units / sec")
    ax.set_title("Movement Velocity & Temporal Trend (gray = undetected)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_dataset_comparison(summary_df: pd.DataFrame, dataset_name: str, out_path: Path) -> None:
    """Create bar comparison across videos for key movement & posture indicators."""
    if summary_df.empty:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = summary_df["class_label"].tolist()
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    fig.suptitle(f"{dataset_name.upper()} — Extracted Body Feature Summary", fontsize=12, fontweight="bold")

    metrics = [
        ("body_speed_mean_mean", "Mean Body Speed (norm/s)", "tab:blue"),
        ("torso_inclination_deg_mean", "Mean Torso Inclination (deg)", "tab:orange"),
        ("detection_rate", "Pose Detection Rate", "tab:green"),
    ]
    for ax, (col, title, color) in zip(axes, metrics):
        vals = summary_df[col].to_numpy(dtype=np.float32)
        ax.bar(x, vals, color=color, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def process_dataset_features(
    dataset_name: str,
    config: Dict[str, object],
    project_root: Path,
    visualize: bool = True,
) -> Tuple[pd.DataFrame, Path, Path]:
    """Run Phase 5 feature extraction for all Phase 4 pose sequences in one dataset."""
    outputs_cfg = config["outputs"]  # type: ignore[index]
    fe_cfg = config["feature_extraction"]  # type: ignore[index]

    poses_dir = project_root / outputs_cfg["poses_dir"] / dataset_name
    out_root = project_root / outputs_cfg["body_features_dir"]
    viz_root = project_root / outputs_cfg["feature_viz_dir"]
    manifests_dir = project_root / outputs_cfg["manifests_dir"]

    min_vis = float(fe_cfg.get("min_visibility", 0.3))
    rolling_w = int(fe_cfg.get("rolling_window", 5))
    low_cov_thr = float(fe_cfg.get("low_coverage_threshold", 0.4))
    default_fps = float(fe_cfg.get("default_fps", 25.0))
    default_interval = int(fe_cfg.get("frame_interval_fallback", 5))

    dt_lookup = _load_video_dt_lookup(
        manifests_dir / f"video_frames_{dataset_name}.csv", default_fps, default_interval
    )
    npz_files = sorted(poses_dir.rglob("landmarks.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No landmarks.npz files found in {poses_dir}")

    LOGGER.info("[%s] Extracting body movement features for %d sequences ...", dataset_name, len(npz_files))
    summary_rows: List[Dict[str, object]] = []
    manifest_rows: List[Dict[str, object]] = []

    for npz_path in npz_files:
        video_stem = npz_path.parent.name
        class_label = npz_path.parent.parent.name
        data = np.load(npz_path, allow_pickle=False)
        landmarks = data["landmarks"]
        detected_mask = data["detected_mask"].astype(bool)
        dt_sec = dt_lookup.get(video_stem, default_interval / default_fps)

        result = extract_features_from_sequence(
            landmarks=landmarks,
            detected_mask=detected_mask,
            dt_sec=dt_sec,
            min_visibility=min_vis,
            rolling_window=rolling_w,
            low_coverage_threshold=low_cov_thr,
        )

        vid_out_dir = out_root / dataset_name / class_label / video_stem
        vid_out_dir.mkdir(parents=True, exist_ok=True)
        feat_npz = vid_out_dir / "features.npz"
        feat_csv = vid_out_dir / "features.csv"

        np.savez_compressed(
            feat_npz,
            sequence_features=result["sequence_features"],
            feature_names=np.array(result["feature_names"]),
            summary_vector=result["summary_vector"],
            summary_names=np.array(result["summary_names"]),
            normalized_coords=result["normalized_coords"],
            detected_mask=detected_mask,
            dt_sec=np.float32(dt_sec),
            torso_scale=np.float32(result["torso_scale"]),
        )
        result["frame_df"].to_csv(feat_csv, index=False)  # type: ignore[union-attr]

        viz_path_str = ""
        if visualize:
            viz_path = viz_root / dataset_name / class_label / video_stem / "feature_curves.png"
            plot_video_feature_curves(
                frame_df=result["frame_df"],  # type: ignore[arg-type]
                detected_mask=detected_mask,
                title=f"{dataset_name.upper()} / {class_label} — {video_stem} (det={result['detection_rate']*100:.0f}%)",
                out_path=viz_path,
            )
            viz_path_str = str(viz_path)

        row_meta: Dict[str, object] = {
            "dataset": dataset_name,
            "class_label": class_label,
            "video_stem": video_stem,
            "num_features": len(result["feature_names"]),  # type: ignore[arg-type]
            "low_coverage": bool(result["low_coverage"]),
        }
        row_meta.update(result["summary_dict"])  # type: ignore[arg-type]
        summary_rows.append(row_meta)

        manifest_rows.append(
            {
                "dataset": dataset_name,
                "class_label": class_label,
                "video_stem": video_stem,
                "frame_count": int(landmarks.shape[0]),
                "num_features": len(result["feature_names"]),  # type: ignore[arg-type]
                "detection_rate": round(float(result["detection_rate"]), 4),
                "low_coverage": bool(result["low_coverage"]),
                "torso_scale": round(float(result["torso_scale"]), 5),
                "dt_sec": round(dt_sec, 5),
                "features_npz": str(feat_npz),
                "features_csv": str(feat_csv),
                "viz_path": viz_path_str,
                "status": "ok",
            }
        )
        LOGGER.info(
            "[%s/%s] %s | shape=%s det=%.1f%% low_cov=%s mean_speed=%.3f",
            dataset_name,
            class_label,
            video_stem,
            list(result["sequence_features"].shape),  # type: ignore[union-attr]
            float(result["detection_rate"]) * 100.0,
            bool(result["low_coverage"]),
            float(result["summary_dict"]["body_speed_mean_mean"]),  # type: ignore[index]
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = out_root / f"{dataset_name}_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    manifest_csv = manifests_dir / f"body_features_{dataset_name}.csv"
    manifest_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(manifest_rows).to_csv(manifest_csv, index=False)

    if visualize:
        plot_dataset_comparison(
            summary_df, dataset_name, viz_root / f"{dataset_name}_comparison.png"
        )

    LOGGER.info("Saved %s summary -> %s | manifest -> %s", dataset_name, summary_csv, manifest_csv)
    return summary_df, summary_csv, manifest_csv


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 5: Extract normalized body movement features from MediaPipe landmarks."
    )
    parser.add_argument("--config", default="configs/dataset_paths.yaml")
    parser.add_argument("--dataset", choices=["ucf101", "hmdb51", "both"], default="both")
    parser.add_argument("--no-visualize", action="store_true", help="Skip Matplotlib chart generation.")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    project_root = Path(__file__).resolve().parents[1]
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = project_root / cfg_path
    config = load_config(cfg_path)

    log_file = project_root / config["outputs"]["logs_dir"] / "feature_extraction.log"  # type: ignore[index]
    setup_logging(log_file=log_file)

    targets = ["ucf101", "hmdb51"] if args.dataset == "both" else [args.dataset]
    for ds in targets:
        process_dataset_features(
            dataset_name=ds,
            config=config,
            project_root=project_root,
            visualize=not args.no_visualize,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
