"""Read-only parser and preprocessing module for NTU RGB+D 60 `.skeleton` files.

Original files under `datasets/NTU_RGBD/nturgb+d_skeletons/` are NEVER modified.
This module parses raw Kinect v2 ASCII `.skeleton` sequences into structured
NumPy arrays, extracts metadata from filenames, applies optional denoising /
body-selection / centering / scaling / temporal resampling, and writes
preprocessed outputs only to a user-specified output directory.

NTU RGB+D 60 `.skeleton` format:
    Line 1: frame_count (int)
    For each frame:
        body_count (int)
        For each body:
            body header (10 fields):
                bodyID clipedEdges handLeftConfidence handLeftState
                handRightConfidence handRightState isResticted
                leanX leanY trackingState
            joint_count (int, expected 25)
            For each joint (12 fields):
                x y z depthX depthY colorX colorY
                orientationW orientationX orientationY orientationZ
                trackingState
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

FILENAME_PATTERN = re.compile(
    r"^S(?P<setup>\d{3})C(?P<camera>\d{3})P(?P<subject>\d{3})"
    r"R(?P<replication>\d{3})A(?P<action>\d{3})\.skeleton$"
)

# Standard NTU RGB+D 60 action label reference (1-indexed: A001..A060).
# Note: The downloaded nturgb+d_skeletons folder does not include a label file.
NTU60_ACTION_LABELS: Dict[int, str] = {
    1: "drink water",
    2: "eat meal/snack",
    3: "brushing teeth",
    4: "brushing hair",
    5: "drop",
    6: "pickup",
    7: "throw",
    8: "sitting down",
    9: "standing up (from sitting position)",
    10: "clapping",
    11: "reading",
    12: "writing",
    13: "tear up paper",
    14: "wear jacket",
    15: "take off jacket",
    16: "wear a shoe",
    17: "take off a shoe",
    18: "wear on glasses",
    19: "take off glasses",
    20: "put on a hat/cap",
    21: "take off a hat/cap",
    22: "cheer up",
    23: "hand waving",
    24: "kicking something",
    25: "reach into pocket",
    26: "hopping (one leg jumping)",
    27: "jump up",
    28: "make a phone call/answer phone",
    29: "playing with phone/tablet",
    30: "typing on a keyboard",
    31: "pointing to something with finger",
    32: "taking a selfie",
    33: "check time (from watch)",
    34: "rub two hands together",
    35: "nod head/bow",
    36: "shake head",
    37: "wipe face",
    38: "salute",
    39: "put the palms together",
    40: "cross hands in front (say stop)",
    41: "sneeze/cough",
    42: "staggering",
    43: "falling",
    44: "touch head (headache)",
    45: "touch chest (stomachache/heart pain)",
    46: "touch back (backache)",
    47: "touch neck (neckache)",
    48: "nausea or vomiting condition",
    49: "use a fan (with hand or paper)/feeling warm",
    50: "punching/slapping other person",
    51: "kicking other person",
    52: "pushing other person",
    53: "pat on back of other person",
    54: "point finger at the other person",
    55: "hugging other person",
    56: "giving something to other person",
    57: "touch other person's pocket",
    58: "handshaking",
    59: "walking towards each other",
    60: "walking apart from each other",
}

# Standard Kinect v2 25-joint names (0-indexed).
KINECT_V2_JOINTS: Tuple[str, ...] = (
    "spine_base",       # 0
    "spine_mid",        # 1
    "neck",             # 2
    "head",             # 3
    "shoulder_left",    # 4
    "elbow_left",       # 5
    "wrist_left",       # 6
    "hand_left",        # 7
    "shoulder_right",   # 8
    "elbow_right",      # 9
    "wrist_right",      # 10
    "hand_right",       # 11
    "hip_left",         # 12
    "knee_left",        # 13
    "ankle_left",       # 14
    "foot_left",        # 15
    "hip_right",        # 16
    "knee_right",       # 17
    "ankle_right",      # 18
    "foot_right",       # 19
    "spine_shoulder",   # 20
    "hand_tip_left",    # 21
    "thumb_left",       # 22
    "hand_tip_right",   # 23
    "thumb_right",      # 24
)

# Undirected bone pairs (0-indexed) matching Kinect v2 hierarchy.
KINECT_V2_BONES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 20), (20, 2), (2, 3),               # torso & head
    (20, 4), (4, 5), (5, 6), (6, 7), (7, 21), (6, 22),  # left arm
    (20, 8), (8, 9), (9, 10), (10, 11), (11, 23), (10, 24),  # right arm
    (0, 12), (12, 13), (13, 14), (14, 15),          # left leg
    (0, 16), (16, 17), (17, 18), (18, 19),          # right leg
)

# Official NTU RGB+D 60 Cross-Subject training subject IDs.
XSUB_TRAIN_SUBJECTS = frozenset({
    1, 2, 4, 5, 8, 9, 13, 14, 15, 16,
    17, 18, 19, 25, 27, 28, 31, 34, 35, 38,
})

# Official NTU RGB+D 60 Cross-View training camera IDs.
XVIEW_TRAIN_CAMERAS = frozenset({2, 3})

NUM_JOINTS = 25
NUM_FIELDS_PER_BODY_HEADER = 10
NUM_FIELDS_PER_JOINT = 12


@dataclasses.dataclass(frozen=True)
class SkeletonMetadata:
    """Metadata parsed from an NTU RGB+D `.skeleton` filename."""

    filepath: Path
    setup: int
    camera: int
    subject: int
    replication: int
    action: int

    @property
    def action_name(self) -> str:
        return NTU60_ACTION_LABELS.get(self.action, f"unknown_{self.action:03d}")

    @property
    def is_interaction(self) -> bool:
        """Actions A050-A060 are mutual two-person interactions."""
        return 50 <= self.action <= 60

    @property
    def xsub_split(self) -> str:
        return "train" if self.subject in XSUB_TRAIN_SUBJECTS else "test"

    @property
    def xview_split(self) -> str:
        return "train" if self.camera in XVIEW_TRAIN_CAMERAS else "test"


@dataclasses.dataclass
class SkeletonSequence:
    """Parsed raw sequence in canonical tensor layout."""

    metadata: SkeletonMetadata
    # Shape: (T, M, V, C) where C = 3 (x, y, z) by default or 12 (all fields).
    coords_3d: np.ndarray          # float32, (T, M, 25, 3)
    depth_2d: np.ndarray           # float32, (T, M, 25, 2)
    color_2d: np.ndarray           # float32, (T, M, 25, 2)
    orientations: np.ndarray       # float32, (T, M, 25, 4) (w, x, y, z)
    tracking_state: np.ndarray     # int8,    (T, M, 25)
    body_ids: np.ndarray           # int64,   (T, M)
    valid_frame_count: int
    total_frame_count: int
    max_bodies_seen: int

    @property
    def is_empty(self) -> bool:
        return self.valid_frame_count == 0


def parse_filename(path: str | Path) -> SkeletonMetadata:
    """Extract S/C/P/R/A identifiers from a `.skeleton` filename."""
    p = Path(path)
    match = FILENAME_PATTERN.match(p.name)
    if not match:
        raise ValueError(f"Filename does not match NTU RGB+D pattern: {p.name}")
    return SkeletonMetadata(
        filepath=p,
        setup=int(match.group("setup")),
        camera=int(match.group("camera")),
        subject=int(match.group("subject")),
        replication=int(match.group("replication")),
        action=int(match.group("action")),
    )


def read_skeleton_file(
    path: str | Path,
    max_bodies: int = 2,
    select_most_active: bool = True,
) -> SkeletonSequence:
    """Read a single `.skeleton` file without modifying it.

    Args:
        path: Path to the `.skeleton` ASCII file.
        max_bodies: Number of body slots (M) in the output array.
        select_most_active: When a sequence contains more than `max_bodies`
            tracked body IDs (e.g., background reflections), keep the
            `max_bodies` IDs with the largest cumulative motion energy.

    Returns:
        `SkeletonSequence` containing parsed 3D/2D/orientation arrays.
    """
    meta = parse_filename(path)
    with meta.filepath.open("r", encoding="utf-8") as fh:
        lines = [line.strip() for line in fh if line.strip()]

    if not lines:
        return _empty_sequence(meta, 0, max_bodies)

    idx = 0
    num_frames = int(lines[idx])
    idx += 1

    # Track per-bodyID frame observations so IDs stay consistent across frames.
    per_frame_bodies: List[Dict[int, Dict[str, np.ndarray]]] = []
    body_id_order: List[int] = []
    body_id_set = set()
    max_bodies_seen = 0
    valid_frames = 0

    for _ in range(num_frames):
        if idx >= len(lines):
            break
        num_bodies = int(lines[idx])
        idx += 1
        max_bodies_seen = max(max_bodies_seen, num_bodies)
        frame_dict: Dict[int, Dict[str, np.ndarray]] = {}

        if num_bodies > 0:
            valid_frames += 1

        for _ in range(num_bodies):
            if idx >= len(lines):
                break
            header = lines[idx].split()
            idx += 1
            if len(header) != NUM_FIELDS_PER_BODY_HEADER:
                raise ValueError(
                    f"Unexpected body header length {len(header)} in {meta.filepath.name}"
                )
            body_id = int(header[0])

            num_joints = int(lines[idx])
            idx += 1
            if num_joints != NUM_JOINTS:
                raise ValueError(
                    f"Expected {NUM_JOINTS} joints, got {num_joints} in {meta.filepath.name}"
                )

            raw = np.empty((NUM_JOINTS, NUM_FIELDS_PER_JOINT), dtype=np.float32)
            for j in range(NUM_JOINTS):
                vals = lines[idx].split()
                idx += 1
                if len(vals) != NUM_FIELDS_PER_JOINT:
                    raise ValueError(
                        f"Expected {NUM_FIELDS_PER_JOINT} joint fields, got {len(vals)} "
                        f"in {meta.filepath.name}"
                    )
                raw[j] = [float(v) for v in vals]

            if body_id not in body_id_set:
                body_id_set.add(body_id)
                body_id_order.append(body_id)

            frame_dict[body_id] = {
                "xyz": raw[:, 0:3],
                "depth": raw[:, 3:5],
                "color": raw[:, 5:7],
                "quat": raw[:, 7:11],
                "state": raw[:, 11].astype(np.int8),
            }

        per_frame_bodies.append(frame_dict)

    t_len = len(per_frame_bodies)
    if t_len == 0 or not body_id_order:
        return _empty_sequence(meta, t_len, max_bodies)

    selected_ids = _choose_body_ids(
        per_frame_bodies, body_id_order, max_bodies, select_most_active
    )

    coords_3d = np.zeros((t_len, max_bodies, NUM_JOINTS, 3), dtype=np.float32)
    depth_2d = np.zeros((t_len, max_bodies, NUM_JOINTS, 2), dtype=np.float32)
    color_2d = np.zeros((t_len, max_bodies, NUM_JOINTS, 2), dtype=np.float32)
    orientations = np.zeros((t_len, max_bodies, NUM_JOINTS, 4), dtype=np.float32)
    tracking_state = np.zeros((t_len, max_bodies, NUM_JOINTS), dtype=np.int8)
    body_ids = np.full((t_len, max_bodies), -1, dtype=np.int64)

    for t, frame_dict in enumerate(per_frame_bodies):
        for m, bid in enumerate(selected_ids):
            obs = frame_dict.get(bid)
            if obs is None:
                continue
            coords_3d[t, m] = obs["xyz"]
            depth_2d[t, m] = obs["depth"]
            color_2d[t, m] = obs["color"]
            orientations[t, m] = obs["quat"]
            tracking_state[t, m] = obs["state"]
            body_ids[t, m] = bid

    return SkeletonSequence(
        metadata=meta,
        coords_3d=coords_3d,
        depth_2d=depth_2d,
        color_2d=color_2d,
        orientations=orientations,
        tracking_state=tracking_state,
        body_ids=body_ids,
        valid_frame_count=valid_frames,
        total_frame_count=t_len,
        max_bodies_seen=max_bodies_seen,
    )


def _empty_sequence(
    meta: SkeletonMetadata, num_frames: int, max_bodies: int
) -> SkeletonSequence:
    return SkeletonSequence(
        metadata=meta,
        coords_3d=np.zeros((num_frames, max_bodies, NUM_JOINTS, 3), dtype=np.float32),
        depth_2d=np.zeros((num_frames, max_bodies, NUM_JOINTS, 2), dtype=np.float32),
        color_2d=np.zeros((num_frames, max_bodies, NUM_JOINTS, 2), dtype=np.float32),
        orientations=np.zeros((num_frames, max_bodies, NUM_JOINTS, 4), dtype=np.float32),
        tracking_state=np.zeros((num_frames, max_bodies, NUM_JOINTS), dtype=np.int8),
        body_ids=np.full((num_frames, max_bodies), -1, dtype=np.int64),
        valid_frame_count=0,
        total_frame_count=num_frames,
        max_bodies_seen=0,
    )


def _choose_body_ids(
    per_frame_bodies: Sequence[Dict[int, Dict[str, np.ndarray]]],
    body_id_order: Sequence[int],
    max_bodies: int,
    select_most_active: bool,
) -> List[int]:
    if len(body_id_order) <= max_bodies or not select_most_active:
        return list(body_id_order[:max_bodies])

    energy: Dict[int, float] = {}
    for bid in body_id_order:
        positions = [f[bid]["xyz"] for f in per_frame_bodies if bid in f]
        if len(positions) < 2:
            energy[bid] = 0.0
            continue
        arr = np.stack(positions, axis=0)  # (T_b, 25, 3)
        # Sum of per-joint spatial standard deviation favors active humans over static noise.
        energy[bid] = float(np.std(arr, axis=0).sum())

    ranked = sorted(body_id_order, key=lambda bid: energy[bid], reverse=True)
    return ranked[:max_bodies]


def fill_missing_frames(coords: np.ndarray) -> np.ndarray:
    """Linearly interpolate missing (all-zero) frames per body.

    Args:
        coords: Array of shape `(T, M, V, C)`.

    Returns:
        Copy of `coords` with internal all-zero frames linearly interpolated
        and leading/trailing gaps edge-padded (bodies with zero valid frames stay zero).
    """
    out = coords.copy()
    t_len, m_len, _, _ = out.shape
    if t_len == 0:
        return out

    time_idx = np.arange(t_len)
    for m in range(m_len):
        valid_mask = np.any(np.abs(out[:, m]) > 1e-6, axis=(1, 2))
        if not np.any(valid_mask) or np.all(valid_mask):
            continue
        valid_t = time_idx[valid_mask]
        flat = out[:, m].reshape(t_len, -1)
        for col in range(flat.shape[1]):
            flat[:, col] = np.interp(time_idx, valid_t, flat[valid_mask, col])
        out[:, m] = flat.reshape(t_len, out.shape[2], out.shape[3])
    return out


def normalize_skeleton(
    coords_3d: np.ndarray,
    center_joint: int = 0,
    scale_pair: Tuple[int, int] = (0, 20),
    align_shoulders: bool = False,
) -> np.ndarray:
    """Normalize 3D skeleton coordinates to be translation/scale (and optionally yaw) invariant.

    Args:
        coords_3d: Array of shape `(T, M, 25, 3)` in meters.
        center_joint: Joint index subtracted from all joints (default 0 = spine_base).
        scale_pair: Two joint indices defining a reference torso length (default spine_base -> spine_shoulder).
        align_shoulders: If True, rotate each sequence around the vertical Y axis using the
            first valid frame's shoulder vector so left->right aligns with +X.

    Returns:
        Normalized array of shape `(T, M, 25, 3)`, dtype float32.
    """
    out = coords_3d.astype(np.float32, copy=True)
    if out.shape[0] == 0:
        return out

    # Subtract origin of the primary body at the first valid frame (keeps inter-person offset intact).
    primary_valid = np.where(np.any(np.abs(out[:, 0]) > 1e-6, axis=(1, 2)))[0]
    if len(primary_valid) == 0:
        return out
    t0 = int(primary_valid[0])
    origin = out[t0, 0, center_joint : center_joint + 1, :].copy()  # (1, 3)

    present = np.any(np.abs(out) > 1e-6, axis=-1, keepdims=True)  # (T, M, V, 1)
    out = np.where(present, out - origin[None, None, :, :], 0.0)

    # Scale by median torso length of primary body across valid frames.
    j_a, j_b = scale_pair
    torso_vecs = out[primary_valid, 0, j_b, :] - out[primary_valid, 0, j_a, :]
    torso_lens = np.linalg.norm(torso_vecs, axis=-1)
    torso_lens = torso_lens[torso_lens > 1e-4]
    if torso_lens.size > 0:
        scale = float(np.median(torso_lens))
        out = out / scale

    if align_shoulders:
        # Left shoulder (4) -> Right shoulder (8) in XZ plane (Y is vertical in Kinect v2).
        sh_vec = out[t0, 0, 8] - out[t0, 0, 4]
        yaw = np.arctan2(sh_vec[2], sh_vec[0])
        cos_y, sin_y = np.cos(-yaw), np.sin(-yaw)
        rot = np.array(
            [[cos_y, 0.0, -sin_y], [0.0, 1.0, 0.0], [sin_y, 0.0, cos_y]],
            dtype=np.float32,
        )
        out = np.einsum("ij,tmvj->tmvi", rot, out)

    return out.astype(np.float32, copy=False)


def resample_temporal(coords: np.ndarray, target_frames: int = 64) -> np.ndarray:
    """Temporally resample a sequence `(T, M, V, C)` to fixed length `target_frames`."""
    if target_frames <= 0:
        raise ValueError("target_frames must be positive")
    t_len = coords.shape[0]
    if t_len == 0:
        return np.zeros((target_frames,) + coords.shape[1:], dtype=coords.dtype)
    if t_len == target_frames:
        return coords.copy()

    src_t = np.linspace(0.0, 1.0, t_len)
    dst_t = np.linspace(0.0, 1.0, target_frames)
    flat = coords.reshape(t_len, -1)
    out = np.empty((target_frames, flat.shape[1]), dtype=np.float32)
    for col in range(flat.shape[1]):
        out[:, col] = np.interp(dst_t, src_t, flat[:, col])
    return out.reshape((target_frames,) + coords.shape[1:])


def compute_bone_vectors(
    coords_3d: np.ndarray, bones: Sequence[Tuple[int, int]] = KINECT_V2_BONES
) -> np.ndarray:
    """Compute bone displacement vectors `(parent -> child)` with shape `(T, M, B, 3)`."""
    return np.stack([coords_3d[:, :, dst, :] - coords_3d[:, :, src, :] for src, dst in bones], axis=2)


def compute_velocity(coords_3d: np.ndarray) -> np.ndarray:
    """Compute first-order temporal velocity `(T, M, V, 3)` (frame 0 is zero)."""
    vel = np.zeros_like(coords_3d, dtype=np.float32)
    if coords_3d.shape[0] > 1:
        vel[1:] = coords_3d[1:] - coords_3d[:-1]
    return vel


def to_gcn_layout(coords: np.ndarray) -> np.ndarray:
    """Transpose `(T, M, V, C)` to ST-GCN / graph-conv layout `(C, T, V, M)`."""
    return np.transpose(coords, (3, 0, 2, 1)).astype(np.float32, copy=False)


def preprocess_sequence(
    path: str | Path,
    target_frames: int = 64,
    max_bodies: int = 2,
    align_shoulders: bool = False,
    include_velocity: bool = False,
    gcn_layout: bool = False,
) -> Dict[str, object]:
    """End-to-end preprocessing for one `.skeleton` file (strictly read-only)."""
    seq = read_skeleton_file(path, max_bodies=max_bodies, select_most_active=True)
    if seq.is_empty:
        return {
            "filename": seq.metadata.filepath.name,
            "is_empty": True,
            "action": seq.metadata.action,
            "action_name": seq.metadata.action_name,
            "xsub_split": seq.metadata.xsub_split,
            "xview_split": seq.metadata.xview_split,
            "data": None,
        }

    filled = fill_missing_frames(seq.coords_3d)
    normed = normalize_skeleton(filled, align_shoulders=align_shoulders)
    resampled = resample_temporal(normed, target_frames=target_frames)

    features = resampled
    if include_velocity:
        vel = compute_velocity(resampled)
        features = np.concatenate([resampled, vel], axis=-1)

    if gcn_layout:
        features = to_gcn_layout(features)

    return {
        "filename": seq.metadata.filepath.name,
        "is_empty": False,
        "action": seq.metadata.action,
        "action_name": seq.metadata.action_name,
        "setup": seq.metadata.setup,
        "camera": seq.metadata.camera,
        "subject": seq.metadata.subject,
        "replication": seq.metadata.replication,
        "is_interaction": seq.metadata.is_interaction,
        "xsub_split": seq.metadata.xsub_split,
        "xview_split": seq.metadata.xview_split,
        "total_frames_raw": seq.total_frame_count,
        "valid_frames_raw": seq.valid_frame_count,
        "max_bodies_seen": seq.max_bodies_seen,
        "data": features,
    }


def scan_dataset(skeleton_dir: str | Path) -> Dict[str, object]:
    """Audit `.skeleton` filenames in `skeleton_dir` without modifying files."""
    root = Path(skeleton_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Skeleton directory not found: {root}")

    setups, cameras, subjects, replications = set(), set(), set(), set()
    action_counts: Dict[int, int] = {}
    bad_files: List[str] = []
    small_files: List[Tuple[str, int]] = []
    total_files = 0
    total_bytes = 0

    for entry in sorted(root.iterdir()):
        if not entry.is_file() or entry.suffix.lower() != ".skeleton":
            continue
        total_files += 1
        size = entry.stat().st_size
        total_bytes += size
        if size < 500:
            small_files.append((entry.name, size))
        try:
            meta = parse_filename(entry)
        except ValueError:
            bad_files.append(entry.name)
            continue
        setups.add(meta.setup)
        cameras.add(meta.camera)
        subjects.add(meta.subject)
        replications.add(meta.replication)
        action_counts[meta.action] = action_counts.get(meta.action, 0) + 1

    return {
        "skeleton_dir": str(root),
        "total_files": total_files,
        "total_bytes": total_bytes,
        "bad_filenames": bad_files,
        "small_files_lt_500B": len(small_files),
        "small_file_samples": small_files[:10],
        "setups": sorted(setups),
        "cameras": sorted(cameras),
        "subjects": sorted(subjects),
        "replications": sorted(replications),
        "num_actions": len(action_counts),
        "action_counts": {f"A{k:03d}": v for k, v in sorted(action_counts.items())},
    }


def export_subset_npz(
    files: Iterable[Path],
    output_path: str | Path,
    target_frames: int = 64,
    max_bodies: int = 2,
    align_shoulders: bool = False,
    include_velocity: bool = False,
    gcn_layout: bool = True,
) -> Dict[str, int]:
    """Preprocess an explicit subset of `.skeleton` files into a compressed `.npz`.

    Original `.skeleton` files are only opened for reading.
    """
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    tensors: List[np.ndarray] = []
    labels: List[int] = []
    names: List[str] = []
    xsub_flags: List[int] = []
    xview_flags: List[int] = []
    skipped_empty = 0

    for fp in files:
        result = preprocess_sequence(
            fp,
            target_frames=target_frames,
            max_bodies=max_bodies,
            align_shoulders=align_shoulders,
            include_velocity=include_velocity,
            gcn_layout=gcn_layout,
        )
        if result["is_empty"] or result["data"] is None:
            skipped_empty += 1
            continue
        tensors.append(result["data"])  # type: ignore[arg-type]
        labels.append(int(result["action"]) - 1)  # 0-indexed class ID
        names.append(str(result["filename"]))
        xsub_flags.append(1 if result["xsub_split"] == "train" else 0)
        xview_flags.append(1 if result["xview_split"] == "train" else 0)

    if tensors:
        data_arr = np.stack(tensors, axis=0)
    else:
        data_arr = np.empty((0,), dtype=np.float32)

    np.savez_compressed(
        out_file,
        data=data_arr,
        labels=np.array(labels, dtype=np.int64),
        filenames=np.array(names),
        xsub_is_train=np.array(xsub_flags, dtype=np.int8),
        xview_is_train=np.array(xview_flags, dtype=np.int8),
    )
    return {"saved": len(tensors), "skipped_empty": skipped_empty}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only inspection and preprocessing utility for NTU RGB+D 60 skeletons."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="Scan skeleton directory and print summary JSON.")
    p_scan.add_argument(
        "--dir",
        default="datasets/NTU_RGBD/nturgb+d_skeletons",
        help="Path to nturgb+d_skeletons directory.",
    )

    p_sample = sub.add_parser("inspect-file", help="Parse and summarize one .skeleton file.")
    p_sample.add_argument("file", help="Path to a single .skeleton file.")
    p_sample.add_argument("--target-frames", type=int, default=64)
    p_sample.add_argument("--gcn-layout", action="store_true")

    args = parser.parse_args()
    if args.command == "scan":
        print(json.dumps(scan_dataset(args.dir), indent=2))
    elif args.command == "inspect-file":
        res = preprocess_sequence(
            args.file,
            target_frames=args.target_frames,
            gcn_layout=args.gcn_layout,
        )
        data = res.pop("data")
        res["preprocessed_shape"] = list(data.shape) if data is not None else None
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
