"""Body-dimension-normalized two-person interaction features for hugging/social actions.

Takes tracked Person A and Person B MediaPipe 33-landmark sequences `(T, 33, 5)`
(produced by `src.pose_detection.track_two_person_sequences`) and computes 14
temporal interaction descriptors per frame:
  1. Torso-center distance (normalized by average torso length)
  2. Shoulder-to-shoulder center distance (normalized)
  3. Relative torso orientation cosine similarity & shoulder-line cosine
  4. Relative arm positions (Person A wrists -> Person B torso, B -> A)
  5. Closest wrist-to-opposite-shoulder distance
  6. Arm wrapping / crossing indicator around opposite person's torso
  7. Relative body movement speed across consecutive both-detected frames
  8. Close body contact flag, cumulative duration (seconds), and rolling trends

All features cleanly output `0.0` (never NaN/Inf or fake spikes) when fewer than
two people are detected or key landmarks have low visibility.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24

EPS = 1e-6
CLOSE_CONTACT_TORSO_DIST_THRESH = 1.35
DEFAULT_INTERACTION_MIN_VIS = 0.25
DEFAULT_ROLLING_WINDOW = 5

INTERACTION_FEATURE_COLUMNS: Tuple[str, ...] = (
    "two_person_detected",
    "inter_torso_dist",
    "inter_shoulder_dist",
    "inter_torso_orient_cos",
    "inter_shoulder_line_cos",
    "inter_arm_reach_a_to_b",
    "inter_arm_reach_b_to_a",
    "inter_wrist_to_opp_shoulder_min",
    "inter_arm_wrap_score",
    "inter_rel_body_speed",
    "inter_close_contact_flag",
    "inter_close_contact_cum_sec",
    "inter_torso_dist_roll_mean",
    "inter_wrap_roll_mean",
)


def _valid_pt(lms: np.ndarray, idx: int, min_vis: float) -> Tuple[np.ndarray, bool]:
    if not np.all(np.isfinite(lms[idx, :3])):
        return np.zeros(2, dtype=np.float32), False
    return lms[idx, :2].astype(np.float32), bool(lms[idx, 3] >= min_vis)


def _person_geometry(lms: np.ndarray, min_vis: float) -> Dict[str, object]:
    ls, v_ls = _valid_pt(lms, LEFT_SHOULDER, min_vis)
    rs, v_rs = _valid_pt(lms, RIGHT_SHOULDER, min_vis)
    lh, v_lh = _valid_pt(lms, LEFT_HIP, min_vis)
    rh, v_rh = _valid_pt(lms, RIGHT_HIP, min_vis)
    lw, v_lw = _valid_pt(lms, LEFT_WRIST, min_vis)
    rw, v_rw = _valid_pt(lms, RIGHT_WRIST, min_vis)

    sh_pts = [p for p, ok in ((ls, v_ls), (rs, v_rs)) if ok]
    hip_pts = [p for p, ok in ((lh, v_lh), (rh, v_rh)) if ok]
    if not sh_pts and not hip_pts:
        return {"valid": False}

    sh_center = np.mean(sh_pts, axis=0) if sh_pts else np.mean(hip_pts, axis=0)
    hip_center = np.mean(hip_pts, axis=0) if hip_pts else sh_center
    torso_center = 0.5 * (sh_center + hip_center)
    torso_vec = sh_center - hip_center
    torso_len = float(np.linalg.norm(torso_vec)) if (sh_pts and hip_pts) else 0.0
    sh_width = float(np.linalg.norm(ls - rs)) if (v_ls and v_rs) else 0.0
    sh_vec = (ls - rs) if (v_ls and v_rs) else None

    scale = torso_len if torso_len > 0.04 else (sh_width * 1.4 if sh_width > 0.04 else 0.0)
    return {
        "valid": True,
        "sh_center": sh_center,
        "hip_center": hip_center,
        "torso_center": torso_center,
        "torso_vec": torso_vec,
        "torso_len": torso_len,
        "sh_width": sh_width,
        "sh_vec": sh_vec,
        "scale": scale,
        "shoulders": [(ls, v_ls), (rs, v_rs)],
        "wrists": [(lw, v_lw), (rw, v_rw)],
    }


def _cos_sim(v1: np.ndarray, v2: np.ndarray) -> float:
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 < EPS or n2 < EPS:
        return 0.0
    return float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))


def _arm_reach_and_wrap(
    actor_wrists: List[Tuple[np.ndarray, bool]],
    target: Dict[str, object],
    scale: float,
) -> Tuple[float, float, float]:
    """Return `(mean_reach_to_torso, min_wrist_to_opp_shoulder, wrap_score)`."""
    t_center: np.ndarray = target["torso_center"]  # type: ignore[assignment]
    t_sh: List[Tuple[np.ndarray, bool]] = target["shoulders"]  # type: ignore[assignment]
    t_width = max(float(target["sh_width"]), scale * 0.45, EPS)  # type: ignore[arg-type]

    valid_wrists = [w for w, ok in actor_wrists if ok]
    if not valid_wrists:
        return 0.0, 0.0, 0.0

    torso_dists = [float(np.linalg.norm(w - t_center)) / scale for w in valid_wrists]
    opp_sh_pts = [p for p, ok in t_sh if ok]
    if opp_sh_pts:
        sh_dists = [float(np.linalg.norm(w - sp)) / scale for w in valid_wrists for sp in opp_sh_pts]
        min_sh = min(sh_dists)
    else:
        min_sh = min(torso_dists)

    # Wrap score in [0, 1]: high when a wrist reaches close to the opposite torso / far shoulder.
    # Clamped smoothly using normalized distance relative to target shoulder width.
    wrap_vals = [float(np.clip(1.0 - (d / 1.4), 0.0, 1.0)) for d in torso_dists]
    if opp_sh_pts and len(opp_sh_pts) == 2:
        # Check horizontal crossing toward the far side of the target's shoulder span.
        cross_bonus = 0.0
        for w in valid_wrists:
            d0 = float(np.linalg.norm(w - opp_sh_pts[0])) / scale
            d1 = float(np.linalg.norm(w - opp_sh_pts[1])) / scale
            if min(d0, d1) < max(0.75, t_width / scale):
                cross_bonus = max(cross_bonus, float(np.clip(1.0 - min(d0, d1) / 1.1, 0.0, 1.0)))
        wrap_score = max(float(np.mean(wrap_vals)), cross_bonus)
    else:
        wrap_score = float(np.mean(wrap_vals))

    return float(np.mean(torso_dists)), float(min_sh), float(np.clip(wrap_score, 0.0, 1.0))


def schema_requires_interactions(feature_names: Sequence[str]) -> bool:
    """Return True if any authoritative interaction column is present in `feature_names`."""
    inter_set = set(INTERACTION_FEATURE_COLUMNS)
    return any(col in inter_set for col in feature_names)


def merge_pose_and_interaction_features(
    pose_df: pd.DataFrame,
    inter_df: pd.DataFrame,
) -> pd.DataFrame:
    """Validate and merge pose features with the authoritative interaction feature schema."""
    missing = [c for c in INTERACTION_FEATURE_COLUMNS if c not in inter_df.columns]
    if missing:
        raise ValueError(
            f"Interaction DataFrame missing required columns ({len(missing)}): {missing}"
        )
    if len(pose_df) != len(inter_df):
        raise ValueError(
            f"Frame count mismatch when merging pose ({len(pose_df)}) and interaction ({len(inter_df)}) features."
        )
    ordered_inter = (
        inter_df.loc[:, list(INTERACTION_FEATURE_COLUMNS)]
        .reset_index(drop=True)
        .astype(np.float32)
        .replace([np.inf, -np.inf], 0.0)
        .fillna(0.0)
    )
    ordered_pose = (
        pose_df.reset_index(drop=True)
        .astype(np.float32)
        .replace([np.inf, -np.inf], 0.0)
        .fillna(0.0)
    )
    dup = set(ordered_pose.columns) & set(ordered_inter.columns)
    if dup:
        raise ValueError(f"Duplicate feature columns across pose and interaction schemas: {sorted(dup)}")
    return pd.concat([ordered_pose, ordered_inter], axis=1)


def validate_feature_dataframe(
    frame_df: pd.DataFrame,
    expected_columns: Sequence[str],
) -> np.ndarray:
    """Validate exact column presence/order and return finite `(T, F)` float32 matrix."""
    expected = list(expected_columns)
    missing = [c for c in expected if c not in frame_df.columns]
    if missing:
        raise ValueError(
            f"Feature schema mismatch: missing {len(missing)} required column(s) {missing}. "
            f"Expected {len(expected)} columns, got {len(frame_df.columns)}."
        )
    if frame_df.empty:
        return np.zeros((0, len(expected)), dtype=np.float32)
    mat = frame_df.loc[:, expected].to_numpy(dtype=np.float32, copy=True)
    return np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)


def extract_interaction_features(
    lms_a: np.ndarray,
    mask_a: np.ndarray,
    lms_b: np.ndarray,
    mask_b: np.ndarray,
    dt_sec: float = 0.2,
    min_visibility: float = DEFAULT_INTERACTION_MIN_VIS,
    close_dist_thresh: float = CLOSE_CONTACT_TORSO_DIST_THRESH,
    rolling_window: int = DEFAULT_ROLLING_WINDOW,
) -> pd.DataFrame:
    """Compute `(T, 14)` float32 DataFrame of normalized two-person interaction features."""
    t_len = int(lms_a.shape[0])
    if not (len(mask_a) == t_len and lms_b.shape[0] == t_len and len(mask_b) == t_len):
        raise ValueError(
            f"Mismatched sequence lengths: lms_a={t_len}, mask_a={len(mask_a)}, "
            f"lms_b={lms_b.shape[0]}, mask_b={len(mask_b)}"
        )
    if t_len == 0:
        return pd.DataFrame(
            {c: np.zeros(0, dtype=np.float32) for c in INTERACTION_FEATURE_COLUMNS},
            columns=list(INTERACTION_FEATURE_COLUMNS),
        )
    safe_dt = max(float(dt_sec), EPS)
    cols: Dict[str, np.ndarray] = {c: np.zeros(t_len, dtype=np.float32) for c in INTERACTION_FEATURE_COLUMNS}
    prev_rel_vec: np.ndarray | None = None
    prev_scale = 1.0
    cum_contact_sec = 0.0

    for t in range(t_len):
        if not (bool(mask_a[t]) and bool(mask_b[t])):
            prev_rel_vec = None
            cols["inter_close_contact_cum_sec"][t] = cum_contact_sec
            continue

        ga = _person_geometry(lms_a[t], min_visibility)
        gb = _person_geometry(lms_b[t], min_visibility)
        if not (ga["valid"] and gb["valid"]):
            prev_rel_vec = None
            cols["inter_close_contact_cum_sec"][t] = cum_contact_sec
            continue

        scales = [float(s) for s in (ga["scale"], gb["scale"]) if float(s) > 0.04]  # type: ignore[arg-type]
        if not scales:
            prev_rel_vec = None
            cols["inter_close_contact_cum_sec"][t] = cum_contact_sec
            continue
        avg_scale = float(np.mean(scales))

        tc_a: np.ndarray = ga["torso_center"]  # type: ignore[assignment]
        tc_b: np.ndarray = gb["torso_center"]  # type: ignore[assignment]
        sc_a: np.ndarray = ga["sh_center"]  # type: ignore[assignment]
        sc_b: np.ndarray = gb["sh_center"]  # type: ignore[assignment]

        rel_vec = tc_b - tc_a
        torso_dist = float(np.linalg.norm(rel_vec)) / avg_scale
        shoulder_dist = float(np.linalg.norm(sc_b - sc_a)) / avg_scale
        torso_cos = _cos_sim(ga["torso_vec"], gb["torso_vec"])  # type: ignore[arg-type]
        sh_cos = (
            _cos_sim(ga["sh_vec"], gb["sh_vec"])  # type: ignore[arg-type]
            if (ga["sh_vec"] is not None and gb["sh_vec"] is not None)
            else 0.0
        )

        reach_ab, min_sh_ab, wrap_ab = _arm_reach_and_wrap(ga["wrists"], gb, avg_scale)  # type: ignore[arg-type]
        reach_ba, min_sh_ba, wrap_ba = _arm_reach_and_wrap(gb["wrists"], ga, avg_scale)  # type: ignore[arg-type]
        wrap_score = 0.5 * (wrap_ab + wrap_ba)
        min_sh_dist = (
            min(min_sh_ab, min_sh_ba)
            if (min_sh_ab > 0 and min_sh_ba > 0)
            else max(min_sh_ab, min_sh_ba)
        )

        rel_speed = 0.0
        if prev_rel_vec is not None:
            rel_speed = float(np.linalg.norm(rel_vec - prev_rel_vec)) / (max(0.5 * (avg_scale + prev_scale), EPS) * safe_dt)
        prev_rel_vec = rel_vec
        prev_scale = avg_scale

        is_close = 1.0 if torso_dist <= close_dist_thresh else 0.0
        if is_close > 0.5:
            cum_contact_sec += safe_dt

        cols["two_person_detected"][t] = 1.0
        cols["inter_torso_dist"][t] = min(torso_dist, 12.0)
        cols["inter_shoulder_dist"][t] = min(shoulder_dist, 12.0)
        cols["inter_torso_orient_cos"][t] = torso_cos
        cols["inter_shoulder_line_cos"][t] = sh_cos
        cols["inter_arm_reach_a_to_b"][t] = min(reach_ab, 12.0)
        cols["inter_arm_reach_b_to_a"][t] = min(reach_ba, 12.0)
        cols["inter_wrist_to_opp_shoulder_min"][t] = min(min_sh_dist, 12.0)
        cols["inter_arm_wrap_score"][t] = wrap_score
        cols["inter_rel_body_speed"][t] = min(rel_speed, 25.0)
        cols["inter_close_contact_flag"][t] = is_close
        cols["inter_close_contact_cum_sec"][t] = cum_contact_sec

    w = max(1, int(rolling_window))
    cols["inter_torso_dist_roll_mean"] = (
        pd.Series(cols["inter_torso_dist"], dtype=np.float32)
        .rolling(window=w, min_periods=1)
        .mean()
        .to_numpy(dtype=np.float32)
    )
    cols["inter_wrap_roll_mean"] = (
        pd.Series(cols["inter_arm_wrap_score"], dtype=np.float32)
        .rolling(window=w, min_periods=1)
        .mean()
        .to_numpy(dtype=np.float32)
    )
    return (
        pd.DataFrame(cols, columns=list(INTERACTION_FEATURE_COLUMNS))
        .astype(np.float32)
        .replace([np.inf, -np.inf], 0.0)
        .fillna(0.0)
    )


def summarize_interaction_features(
    inter_df: pd.DataFrame,
    dt_sec: float,
    max_persons_detected: int = 0,
) -> Dict[str, object]:
    """Summarize two-person interaction metrics strictly over two-person detected frames."""
    if inter_df.empty:
        return {
            "max_persons_detected": int(max_persons_detected),
            "two_person_frames": 0,
            "two_person_ratio": 0.0,
            "mean_torso_distance": None,
            "min_torso_distance": None,
            "mean_shoulder_distance": None,
            "mean_torso_orient_cos": None,
            "mean_arm_wrap_score": 0.0,
            "mean_rel_body_speed": 0.0,
            "close_contact_frames": 0,
            "close_contact_ratio": 0.0,
            "close_contact_duration_sec": 0.0,
        }

    both = inter_df["two_person_detected"].to_numpy(dtype=np.float32) > 0.5
    n_both = int(both.sum())
    n_tot = len(inter_df)
    if n_both == 0:
        return {
            "max_persons_detected": int(max_persons_detected),
            "two_person_frames": 0,
            "two_person_ratio": 0.0,
            "mean_torso_distance": None,
            "min_torso_distance": None,
            "mean_shoulder_distance": None,
            "mean_torso_orient_cos": None,
            "mean_arm_wrap_score": 0.0,
            "mean_rel_body_speed": 0.0,
            "close_contact_frames": 0,
            "close_contact_ratio": 0.0,
            "close_contact_duration_sec": 0.0,
        }

    sub = inter_df.loc[both]
    close_n = int((sub["inter_close_contact_flag"] > 0.5).sum())
    consec = np.zeros(n_tot, dtype=bool)
    if n_tot > 1:
        consec[1:] = both[1:] & both[:-1]
    rel_spd = float(inter_df.loc[consec, "inter_rel_body_speed"].mean()) if consec.any() else 0.0

    return {
        "max_persons_detected": int(max(max_persons_detected, 2)),
        "two_person_frames": n_both,
        "two_person_ratio": round(n_both / max(n_tot, 1), 4),
        "mean_torso_distance": round(float(sub["inter_torso_dist"].mean()), 3),
        "min_torso_distance": round(float(sub["inter_torso_dist"].min()), 3),
        "mean_shoulder_distance": round(float(sub["inter_shoulder_dist"].mean()), 3),
        "mean_torso_orient_cos": round(float(sub["inter_torso_orient_cos"].mean()), 3),
        "mean_arm_wrap_score": round(float(sub["inter_arm_wrap_score"].mean()), 3),
        "mean_rel_body_speed": round(rel_spd, 3),
        "close_contact_frames": close_n,
        "close_contact_ratio": round(close_n / max(n_tot, 1), 4),
        "close_contact_duration_sec": round(close_n * max(float(dt_sec), EPS), 2),
    }
