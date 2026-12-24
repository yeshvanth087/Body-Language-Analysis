"""Phase 4 tests for `src/pose_detection.py`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import pose_detection as pd_mod  # noqa: E402


@pytest.fixture(scope="module")
def config() -> dict:
    return pd_mod.load_config(PROJECT_ROOT / "configs" / "dataset_paths.yaml")


def test_no_person_frame_handled_gracefully(config: dict, tmp_path: Path) -> None:
    blank = np.zeros((224, 224, 3), dtype=np.uint8)
    model_path = PROJECT_ROOT / config["pose_detection"]["model_path"]

    with pd_mod.PoseDetector(model_path=model_path, auto_download=False) as detector:
        res = detector.detect_image(blank, frame_index=0, frame_name="blank.jpg")

    assert res.detected is False
    assert res.landmarks.shape == (33, 5)
    assert np.all(res.landmarks == 0.0)

    viz = pd_mod.draw_landmarks_on_image(blank, res, label_text="blank")
    assert viz.shape == (224, 224, 3)

    npz_path, json_path = pd_mod.save_pose_outputs("test", "none", "blank_vid", [res], tmp_path)
    data = np.load(npz_path, allow_pickle=False)
    assert data["landmarks"].shape == (1, 33, 5)
    assert data["detected_mask"].tolist() == [False]
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["detected_count"] == 0 and payload["frames"][0]["detected"] is False


@pytest.mark.parametrize("dataset", ["ucf101", "hmdb51"])
def test_saved_pose_outputs_and_visualizations(dataset: str, config: dict) -> None:
    poses_dir = PROJECT_ROOT / config["outputs"]["poses_dir"] / dataset
    manifest = PROJECT_ROOT / config["outputs"]["manifests_dir"] / f"poses_{dataset}.csv"

    assert manifest.is_file(), f"Missing pose manifest: {manifest}"
    npz_files = sorted(poses_dir.rglob("landmarks.npz"))
    assert len(npz_files) >= 5, f"Expected >= 5 {dataset} pose NPZ files, got {len(npz_files)}"

    any_detected = False
    for npz_path in npz_files:
        json_path = npz_path.with_suffix(".json")
        assert json_path.is_file(), f"Missing matching JSON: {json_path}"

        arr = np.load(npz_path, allow_pickle=False)
        lms = arr["landmarks"]
        wlms = arr["world_landmarks"]
        mask = arr["detected_mask"]
        assert lms.ndim == 3 and lms.shape[1:] == (33, 5)
        assert wlms.shape == lms.shape
        assert mask.shape == (lms.shape[0],)
        assert np.isfinite(lms).all()

        payload = json.loads(json_path.read_text(encoding="utf-8"))
        assert payload["num_landmarks"] == 33
        assert payload["feature_columns"] == ["x", "y", "z", "visibility", "presence"]
        assert payload["frame_count"] == lms.shape[0]

        if mask.any():
            any_detected = True
            det_frame = next(f for f in payload["frames"] if f["detected"])
            assert len(det_frame["landmarks"]) == 33
            for key in ("x", "y", "z", "visibility", "presence"):
                assert key in det_frame["landmarks"][0]

    assert any_detected, f"Expected at least one detected person across {dataset} samples"

    viz_grids = sorted(
        (PROJECT_ROOT / config["outputs"]["pose_viz_dir"] / dataset).rglob("viz_grid.jpg")
    )
    assert len(viz_grids) >= 5
    img = cv2.imread(str(viz_grids[0]))
    assert img is not None and img.size > 0
