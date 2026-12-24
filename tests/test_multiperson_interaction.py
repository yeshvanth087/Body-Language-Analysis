"""Regression tests for multi-person tracking, interaction features, and OOD uncertainty."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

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
    assert "outside supported classes" in str(unc["status"]).lower()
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
