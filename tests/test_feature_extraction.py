"""Phase 5 tests for `src/feature_extraction.py`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import feature_extraction as fe  # noqa: E402


def _make_synthetic_pose(t_len: int = 12, scale: float = 1.0, offset: tuple = (0.0, 0.0, 0.0)) -> np.ndarray:
    """Create a synthetic standing pose with moving wrists."""
    lms = np.zeros((t_len, 33, 5), dtype=np.float32)
    lms[:, :, 3] = 0.95  # high visibility
    lms[:, :, 4] = 0.95

    base = np.zeros((33, 3), dtype=np.float32)
    base[fe.NOSE] = [0.0, -0.45, 0.0]
    base[fe.LEFT_EAR] = [-0.07, -0.46, 0.0]
    base[fe.RIGHT_EAR] = [0.07, -0.46, 0.0]
    base[fe.LEFT_SHOULDER] = [-0.15, -0.30, 0.0]
    base[fe.RIGHT_SHOULDER] = [0.15, -0.30, 0.0]
    base[fe.LEFT_ELBOW] = [-0.25, -0.15, 0.0]
    base[fe.RIGHT_ELBOW] = [0.25, -0.15, 0.0]
    base[fe.LEFT_WRIST] = [-0.30, 0.0, 0.0]
    base[fe.RIGHT_WRIST] = [0.30, 0.0, 0.0]
    base[fe.LEFT_HIP] = [-0.10, 0.0, 0.0]
    base[fe.RIGHT_HIP] = [0.10, 0.0, 0.0]
    base[fe.LEFT_KNEE] = [-0.10, 0.30, 0.0]
    base[fe.RIGHT_KNEE] = [0.10, 0.30, 0.0]
    base[fe.LEFT_ANKLE] = [-0.10, 0.60, 0.0]
    base[fe.RIGHT_ANKLE] = [0.10, 0.60, 0.0]

    off = np.array(offset, dtype=np.float32)
    for t in range(t_len):
        pose = base.copy()
        pose[fe.RIGHT_WRIST, 1] -= 0.15 * np.sin(t * 0.5)
        lms[t, :, :3] = pose * scale + off
    return lms


def test_translation_and_scale_invariance() -> None:
    p1 = _make_synthetic_pose(t_len=10, scale=1.0, offset=(0.0, 0.0, 0.0))
    p2 = _make_synthetic_pose(t_len=10, scale=2.5, offset=(0.4, -0.2, 0.3))
    mask = np.ones(10, dtype=bool)

    r1 = fe.extract_features_from_sequence(p1, mask, dt_sec=0.2)
    r2 = fe.extract_features_from_sequence(p2, mask, dt_sec=0.2)

    # All geometric & kinematic features should match under translation + uniform scaling.
    cols = [
        "l_shoulder_angle_deg",
        "r_elbow_angle_deg",
        "l_hip_angle_deg",
        "torso_inclination_deg",
        "dist_wrist_wrist",
        "vel_r_wrist",
    ]
    for c in cols:
        np.testing.assert_allclose(r1["frame_df"][c], r2["frame_df"][c], atol=1e-3, rtol=1e-3)


def test_missing_and_low_visibility_handling() -> None:
    p = _make_synthetic_pose(t_len=10)
    mask = np.ones(10, dtype=bool)
    mask[3:5] = False  # undetected gap
    p[2, fe.LEFT_WRIST, 3] = 0.05  # low visibility
    p[2, fe.LEFT_WRIST, :3] = [99.0, 99.0, 99.0]  # bogus outlier should be ignored

    res = fe.extract_features_from_sequence(p, mask, dt_sec=0.2, min_visibility=0.3)
    assert np.isfinite(res["sequence_features"]).all()
    assert np.isfinite(res["summary_vector"]).all()
    assert res["detection_rate"] == pytest.approx(0.8)
    # Outlier at frame 2 must not blow up wrist displacement.
    assert float(res["frame_df"]["disp_l_wrist"].max()) < 1.0


def test_all_undetected_sequence_produces_finite_zeros() -> None:
    lms = np.zeros((5, 33, 5), dtype=np.float32)
    mask = np.zeros(5, dtype=bool)
    res = fe.extract_features_from_sequence(lms, mask, dt_sec=0.2)
    assert res["low_coverage"] is True
    assert np.isfinite(res["sequence_features"]).all()
    assert np.isfinite(res["summary_vector"]).all()


@pytest.mark.parametrize("dataset", ["ucf101", "hmdb51"])
def test_saved_feature_outputs_and_plots(dataset: str) -> None:
    cfg = fe.load_config(PROJECT_ROOT / "configs" / "dataset_paths.yaml")
    out_root = PROJECT_ROOT / cfg["outputs"]["body_features_dir"]
    viz_root = PROJECT_ROOT / cfg["outputs"]["feature_viz_dir"]
    manifest_csv = PROJECT_ROOT / cfg["outputs"]["manifests_dir"] / f"body_features_{dataset}.csv"

    assert manifest_csv.is_file()
    summary_csv = out_root / f"{dataset}_summary.csv"
    assert summary_csv.is_file()
    df_sum = pd.read_csv(summary_csv)
    assert len(df_sum) >= 5

    npz_files = sorted((out_root / dataset).rglob("features.npz"))
    assert len(npz_files) >= 5
    for npz_path in npz_files:
        csv_path = npz_path.with_suffix(".csv")
        assert csv_path.is_file()
        arr = np.load(npz_path, allow_pickle=False)
        seq = arr["sequence_features"]
        svec = arr["summary_vector"]
        assert np.isfinite(seq).all() and np.isfinite(svec).all()
        assert seq.shape[1] == len(arr["feature_names"])

    assert (viz_root / f"{dataset}_comparison.png").is_file()
    assert len(list((viz_root / dataset).rglob("feature_curves.png"))) >= 5
