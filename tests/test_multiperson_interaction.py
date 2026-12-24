"""Regression tests for multi-person tracking, interaction features, and OOD uncertainty."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import body_language_pipeline as blp  # noqa: E402
from src import interaction_features as ife  # noqa: E402
from src import pose_detection as pd_mod  # noqa: E402


def _make_person(cx: float, cy: float = 0.5, wrists_at: tuple[tuple[float, float], tuple[float, float]] | None = None) -> pd_mod.PoseFrameResult:
    lms = np.zeros((33, 5), dtype=np.float32)
    lms[:, 3:] = 0.95
    # Torso length = 0.30, shoulder width = 0.16
    lms[11, :2] = [cx - 0.08, cy - 0.15]
    lms[12, :2] = [cx + 0.08, cy - 0.15]
    lms[23, :2] = [cx - 0.06, cy + 0.15]
    lms[24, :2] = [cx + 0.06, cy + 0.15]
    lms[0, :2] = [cx, cy - 0.25]
    if wrists_at is not None:
        lms[15, :2] = wrists_at[0]
        lms[16, :2] = wrists_at[1]
    else:
        lms[15, :2] = [cx - 0.10, cy + 0.05]
        lms[16, :2] = [cx + 0.10, cy + 0.05]
    return pd_mod.PoseFrameResult(0, "f", "", True, lms, lms.copy())


def test_two_person_tracking_preserves_identities_across_swapped_order() -> None:
    # Frame 0: left at x=0.25, right at x=0.75
    # Frame 1: returned in reversed order by detector — IDs must NOT swap!
    f0 = [_make_person(0.25), _make_person(0.75)]
    f1 = [_make_person(0.73), _make_person(0.27)]
    f2 = [_make_person(0.29)]  # only left person visible
    lms_a, mask_a, lms_b, mask_b, max_p = pd_mod.track_two_person_sequences([f0, f1, f2])

    assert max_p == 2
    assert mask_a.tolist() == [True, True, True]
    assert mask_b.tolist() == [True, True, False]
    # Track A stays near x=0.25..0.29; Track B stays near x=0.75..0.73.
    assert lms_a[0, 11, 0] < 0.40 and lms_a[1, 11, 0] < 0.40 and lms_a[2, 11, 0] < 0.40
    assert lms_b[0, 11, 0] > 0.60 and lms_b[1, 11, 0] > 0.60


def test_interaction_features_embrace_vs_apart_vs_single_person() -> None:
    # 1. Close embrace: torsos 0.15 apart, wrists wrapping around opposite torso/shoulders.
    hug_a = np.stack([_make_person(0.42, wrists_at=((0.56, 0.40), (0.58, 0.50))).landmarks for _ in range(5)])
    hug_b = np.stack([_make_person(0.57, wrists_at=((0.43, 0.40), (0.41, 0.50))).landmarks for _ in range(5)])
    df_hug = ife.extract_interaction_features(hug_a, np.ones(5, bool), hug_b, np.ones(5, bool), dt_sec=0.2)
    s_hug = ife.summarize_interaction_features(df_hug, dt_sec=0.2, max_persons_detected=2)

    # 2. Far apart: torsos 0.60 apart, arms by own sides.
    far_a = np.stack([_make_person(0.20).landmarks for _ in range(5)])
    far_b = np.stack([_make_person(0.80).landmarks for _ in range(5)])
    df_far = ife.extract_interaction_features(far_a, np.ones(5, bool), far_b, np.ones(5, bool), dt_sec=0.2)
    s_far = ife.summarize_interaction_features(df_far, dt_sec=0.2, max_persons_detected=2)

    assert s_hug["mean_torso_distance"] < s_far["mean_torso_distance"]
    assert s_hug["mean_arm_wrap_score"] > s_far["mean_arm_wrap_score"]
    assert s_hug["close_contact_ratio"] == 1.0
    assert s_hug["close_contact_duration_sec"] == pytest.approx(1.0, abs=0.01)
    assert s_far["close_contact_ratio"] == 0.0
    assert s_hug["mean_rel_body_speed"] == pytest.approx(0.0, abs=1e-4)

    # 3. Single person only: zero NaNs, zero fake contact duration.
    df_one = ife.extract_interaction_features(far_a, np.ones(5, bool), np.zeros_like(far_b), np.zeros(5, bool), dt_sec=0.2)
    s_one = ife.summarize_interaction_features(df_one, dt_sec=0.2, max_persons_detected=1)
    assert s_one["two_person_frames"] == 0
    assert s_one["close_contact_duration_sec"] == 0.0
    assert np.all(np.isfinite(df_one.to_numpy()))


def test_ood_uncertainty_flags_close_two_person_and_low_margin() -> None:
    # Even a high-confidence UCF101 prediction (0.96) is flagged when close 2-person embrace occurs
    # or when OOD energy score is weak.
    probs_hi = np.array([0.004, 0.006, 0.004, 0.004, 0.004, 0.004, 0.961, 0.004, 0.004, 0.005], dtype=np.float32)
    logits_ood = np.log(probs_hi) + 1.5  # weaker logit magnitude -> higher energy
    unc = blp._evaluate_action_uncertainty(
        probs=probs_hi,
        scaled_logits=logits_ood,
        dataset_name="ucf101",
        pose_detection_rate=0.90,
        two_person_ratio=0.80,
        close_contact_ratio=0.70,
        has_hug_class=False,
    )
    assert unc["uncertain"] is True
    assert "action not confidently recognised" in str(unc["status"]).lower()
    assert len(unc["reasons"]) >= 1

    # Ambiguous Hug 42.2% vs Sit 40.8% must be flagged uncertain by margin & confidence.
    probs_amb = np.array([0.067, 0.422, 0.0, 0.408, 0.103], dtype=np.float32)
    logits_amb = np.log(np.clip(probs_amb, 1e-6, 1.0)) + 2.0
    unc_h = blp._evaluate_action_uncertainty(
        probs=probs_amb,
        scaled_logits=logits_amb,
        dataset_name="hmdb51",
        pose_detection_rate=0.80,
        two_person_ratio=0.70,
        close_contact_ratio=0.60,
        has_hug_class=True,
    )
    assert unc_h["uncertain"] is True
    assert float(unc_h["margin"]) < 0.15


def test_authoritative_interaction_schema_order_dtypes_and_empty() -> None:
    expected = list(ife.INTERACTION_FEATURE_COLUMNS)
    assert len(expected) == 14

    # Empty sequence -> (0, 14) float32 DataFrame with exact column order.
    empty_lms = np.zeros((0, 33, 5), dtype=np.float32)
    empty_mask = np.zeros((0,), dtype=bool)
    empty_df = ife.extract_interaction_features(empty_lms, empty_mask, empty_lms, empty_mask)
    assert list(empty_df.columns) == expected
    assert empty_df.shape == (0, 14)
    assert all(dt == np.float32 for dt in empty_df.dtypes)

    empty_mat = ife.validate_feature_dataframe(empty_df, expected)
    assert empty_mat.shape == (0, 14)
    assert empty_mat.dtype == np.float32

    # Missing column raises descriptive ValueError instead of silent zero-padding or raw KeyError.
    broken = empty_df.drop(columns=["inter_arm_wrap_score"])
    with pytest.raises(ValueError, match="inter_arm_wrap_score"):
        ife.validate_feature_dataframe(broken, expected)

    # Mismatched frame counts fail cleanly.
    with pytest.raises(ValueError, match="Frame count mismatch"):
        ife.merge_pose_and_interaction_features(
            pd.DataFrame({"a": [1.0, 2.0]}),
            ife.extract_interaction_features(
                np.zeros((1, 33, 5), np.float32), np.zeros(1, bool),
                np.zeros((1, 33, 5), np.float32), np.zeros(1, bool),
            ),
        )


def test_rolling_features_and_tracking_gap_handling() -> None:
    seq_a = np.stack([_make_person(0.42).landmarks for _ in range(6)])
    seq_b = np.stack([_make_person(0.58).landmarks for _ in range(6)])
    mask_a = np.array([True, True, False, True, True, True])
    mask_b = np.array([True, True, True, True, False, True])
    df = ife.extract_interaction_features(seq_a, mask_a, seq_b, mask_b, dt_sec=0.2, rolling_window=3)

    assert list(df.columns) == list(ife.INTERACTION_FEATURE_COLUMNS)
    assert all(dt == np.float32 for dt in df.dtypes)
    assert np.all(np.isfinite(df.to_numpy()))
    # Gap frames cleanly emit two_person_detected=0 and zero relative velocity spike on re-entry.
    assert df.loc[2, "two_person_detected"] == 0.0
    assert df.loc[4, "two_person_detected"] == 0.0
    assert df.loc[3, "inter_rel_body_speed"] == 0.0
    assert df.loc[5, "inter_rel_body_speed"] == 0.0
    # Causal rolling mean matches numpy mean over trailing window.
    expected_roll_2 = float(df["inter_torso_dist"].iloc[0:3].mean())
    assert float(df["inter_torso_dist_roll_mean"].iloc[2]) == pytest.approx(expected_roll_2, abs=1e-5)


def test_model_input_dimensionality_and_schema_derivation() -> None:
    ucf_bundle = blp._load_lstm_checkpoint(PROJECT_ROOT / "models" / "action_lstm_ucf101.pt", torch.device("cpu"))
    hmdb_bundle = blp._load_lstm_checkpoint(PROJECT_ROOT / "models" / "action_lstm_hmdb51.pt", torch.device("cpu"))
    assert ucf_bundle is not None and hmdb_bundle is not None

    # UCF101 strictly preserves its 69-feature single-person contract (zero interaction cols).
    assert len(ucf_bundle["feature_names"]) == 69
    assert ucf_bundle["with_interactions"] is False
    assert not ife.schema_requires_interactions(ucf_bundle["feature_names"])

    # HMDB51 requires all 14 authoritative interaction columns in exact order (69 + 14 = 83).
    assert len(hmdb_bundle["feature_names"]) == 83
    assert hmdb_bundle["with_interactions"] is True
    assert hmdb_bundle["feature_names"][-14:] == list(ife.INTERACTION_FEATURE_COLUMNS)
    # Schema detection works directly from feature_names even without metadata flag.
    assert ife.schema_requires_interactions(hmdb_bundle["feature_names"]) is True


def test_cpu_end_to_end_pipeline_with_interactions_and_emotic(tmp_path: Path) -> None:
    hug_vid = PROJECT_ROOT / "extracted_features" / "hmdb51_videos" / "hug"
    sample = sorted(hug_vid.glob("*.avi"))[0]
    report = blp.analyze_video(
        video_path=sample,
        out_dir=tmp_path,
        frame_interval=5,
        max_frames=18,
        emotion_every=6,
        enable_emotic=True,
        render_video=True,
        requested_device="cpu",
    )
    assert report["device"]["selected"] == "cpu"
    assert len(report["action_results"]["ucf101"]) == 5
    assert len(report["action_results"]["hmdb51"]) == 5
    assert "interaction_summary" in report
    assert "action_uncertainty" in report
    assert report["emotion_results"]["enabled"] is True
    for k in ("timeline_csv", "interaction_timeline_csv", "emotion_timeline_csv", "annotated_video", "combined_summary_png", "report_md", "report_json"):
        assert Path(report["outputs"][k]).is_file(), f"Missing output {k}"
