"""Regression tests for Action Recognition (UCF101/HMDB51) & Body Posture pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import action_recognition as ar  # noqa: E402
from src import body_language_pipeline as blp  # noqa: E402
from src import feature_extraction as fe  # noqa: E402
from src import pose_detection as pd_mod  # noqa: E402


def _make_upright_pose(lean_deg: float = 0.0, elbow_90: bool = False) -> np.ndarray:
    lms = np.zeros((33, 5), dtype=np.float32)
    lms[:, 3:] = 0.95
    rad = np.radians(lean_deg)
    mh_x, mh_y = 0.5, 0.7
    ms_x, ms_y = mh_x + 0.30 * np.sin(rad), mh_y - 0.30 * np.cos(rad)
    lms[fe.LEFT_HIP, :3] = [mh_x + 0.08, mh_y, 0.0]
    lms[fe.RIGHT_HIP, :3] = [mh_x - 0.08, mh_y, 0.0]
    lms[fe.LEFT_SHOULDER, :3] = [ms_x + 0.10, ms_y, 0.0]
    lms[fe.RIGHT_SHOULDER, :3] = [ms_x - 0.10, ms_y, 0.0]
    lms[fe.NOSE, :3] = [ms_x, ms_y - 0.10, 0.0]
    lms[fe.LEFT_EAR, :3] = [ms_x + 0.04, ms_y - 0.10, 0.0]
    lms[fe.RIGHT_EAR, :3] = [ms_x - 0.04, ms_y - 0.10, 0.0]
    lms[fe.LEFT_ELBOW, :3] = [ms_x + 0.10, ms_y + 0.15, 0.0]
    lms[fe.RIGHT_ELBOW, :3] = [ms_x - 0.10, ms_y + 0.15, 0.0]
    if elbow_90:
        lms[fe.LEFT_WRIST, :3] = [ms_x + 0.25, ms_y + 0.15, 0.0]
        lms[fe.RIGHT_WRIST, :3] = [ms_x - 0.25, ms_y + 0.15, 0.0]
    else:
        lms[fe.LEFT_WRIST, :3] = [ms_x + 0.10, ms_y + 0.30, 0.0]
        lms[fe.RIGHT_WRIST, :3] = [ms_x - 0.10, ms_y + 0.30, 0.0]
    lms[fe.LEFT_KNEE, :3] = [mh_x + 0.08, mh_y + 0.15, 0.0]
    lms[fe.RIGHT_KNEE, :3] = [mh_x - 0.08, mh_y + 0.15, 0.0]
    lms[fe.LEFT_ANKLE, :3] = [mh_x + 0.08, mh_y + 0.30, 0.0]
    lms[fe.RIGHT_ANKLE, :3] = [mh_x - 0.08, mh_y + 0.30, 0.0]
    return lms


@pytest.mark.parametrize("dataset", ["ucf101", "hmdb51"])
def test_checkpoint_label_mapping_and_no_collapse(dataset: str) -> None:
    ckpt_path = PROJECT_ROOT / "models" / f"action_lstm_{dataset}.pt"
    manifest_path = PROJECT_ROOT / "extracted_features" / "manifests" / f"lstm_subset_{dataset}.csv"
    metrics_path = PROJECT_ROOT / "results" / "action_recognition" / dataset / "metrics.json"

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    df = pd.read_csv(manifest_path)
    classes = list(ckpt["classes"])
    manifest_classes = sorted(df["class_label"].unique().tolist())

    assert classes == sorted(classes)
    assert classes == manifest_classes
    assert int(ckpt["model_state_dict"]["classifier.2.weight"].shape[0]) == len(classes)
    assert int(ckpt["hyperparams"]["num_classes"]) == len(classes)

    # Ensure held-out predictions are not collapsed onto a single dominant class.
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    cm = np.array(metrics["confusion_matrix"])
    predicted_counts = cm.sum(axis=0)
    nonzero_predicted_classes = int((predicted_counts > 0).sum())
    assert nonzero_predicted_classes >= max(3, len(classes) // 2)
    assert float(predicted_counts.max() / max(predicted_counts.sum(), 1)) < 0.65


def test_different_videos_produce_distinct_features_and_valid_probabilities() -> None:
    df = pd.read_csv(PROJECT_ROOT / "extracted_features" / "manifests" / "lstm_subset_ucf101.csv")
    row_a = df[df["class_label"] == "BodyWeightSquats"].iloc[0]
    row_b = df[df["class_label"] == "PushUps"].iloc[0]
    npz_a = np.load(row_a["npz_path"], allow_pickle=False)
    npz_b = np.load(row_b["npz_path"], allow_pickle=False)
    df_a = pd.DataFrame(npz_a["sequence_features"], columns=[str(x) for x in npz_a["feature_names"]])
    df_b = pd.DataFrame(npz_b["sequence_features"], columns=[str(x) for x in npz_b["feature_names"]])

    bundle = blp._load_lstm_checkpoint(PROJECT_ROOT / "models" / "action_lstm_ucf101.pt", torch.device("cpu"))
    assert bundle is not None
    feat_cols = bundle["feature_names"]
    mean_diff = float(np.abs(df_a[feat_cols].to_numpy() - df_b[feat_cols].to_numpy()).mean())
    assert mean_diff > 1.0

    # Verify softmax probability math matches model logits / temperature.
    top_all = blp._predict_lstm_action(bundle, df_a, torch.device("cpu"), top_k=len(bundle["classes"]))
    probs = [float(p["confidence"]) for p in top_all]
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert sum(probs) == pytest.approx(1.0, abs=0.01)
    assert probs == sorted(probs, reverse=True)


def test_posture_angles_and_missing_landmarks_no_false_motion() -> None:
    upright = np.stack([_make_upright_pose(lean_deg=0.0, elbow_90=False) for _ in range(5)])
    res_up = fe.extract_features_from_sequence(upright, np.ones(5, bool), dt_sec=0.2)
    s_up = blp._summarize_posture_cues(res_up["frame_df"], 1.0)
    assert s_up["mean_torso_inclination_deg"] == pytest.approx(0.0, abs=0.1)
    assert s_up["mean_body_speed"] == pytest.approx(0.0, abs=1e-4)
    assert s_up["posture_label"] == "Upright posture"
    assert res_up["frame_df"]["l_elbow_angle_deg"].mean() == pytest.approx(180.0, abs=0.1)

    bent = np.stack([_make_upright_pose(lean_deg=45.0, elbow_90=True) for _ in range(5)])
    res_bent = fe.extract_features_from_sequence(bent, np.ones(5, bool), dt_sec=0.2)
    assert res_bent["frame_df"]["torso_inclination_deg"].mean() == pytest.approx(45.0, abs=0.2)
    assert res_bent["frame_df"]["l_elbow_angle_deg"].mean() == pytest.approx(90.0, abs=0.2)

    # Undetected/zeroed leading frames must NOT pollute posture summary or create motion.
    mixed = np.stack([_make_upright_pose(lean_deg=30.0) for _ in range(6)])
    mask = np.array([False, False, False, True, True, True])
    mixed[:3] = 0.0
    res_mix = fe.extract_features_from_sequence(mixed, mask, dt_sec=0.2)
    s_mix = blp._summarize_posture_cues(res_mix["frame_df"], float(mask.mean()))
    assert s_mix["detected_frames"] == 3
    assert s_mix["valid_speed_frames"] == 2
    assert s_mix["mean_torso_inclination_deg"] == pytest.approx(30.0, abs=0.2)
    assert s_mix["mean_body_speed"] == pytest.approx(0.0, abs=1e-4)


def test_unletterbox_portrait_roundtrip() -> None:
    # Portrait 720x1280 letterboxed to 224x224 has content width=126 centered at x_off=49.
    lms = np.zeros((33, 5), dtype=np.float32)
    lms[:, 0] = 0.5  # center X stays 0.5
    lms[0, 0] = 49.0 / 224.0  # left edge maps to 0.0
    lms[1, 0] = 175.0 / 224.0  # right edge maps to 1.0
    lms[0, 1] = 0.25
    lms[:, 3:] = 0.9
    raw = pd_mod.PoseFrameResult(0, "f0", "", True, lms, lms.copy())
    unp = blp._unletterbox_pose_result(raw, orig_w=720, orig_h=1280, size=224)
    assert unp.landmarks[0, 0] == pytest.approx(0.0, abs=1e-3)
    assert unp.landmarks[1, 0] == pytest.approx(1.0, abs=1e-3)
    assert unp.landmarks[2, 0] == pytest.approx(0.5, abs=1e-3)
    assert unp.landmarks[0, 1] == pytest.approx(0.25, abs=1e-3)


def test_invalid_video_frames_raise_cleanly(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not-a-valid-video")
    with pytest.raises(RuntimeError):
        blp._decode_video_uniform_and_display(corrupt)
