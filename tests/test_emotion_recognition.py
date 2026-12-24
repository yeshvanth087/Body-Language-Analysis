"""Tests for `src/emotion_recognition.py` (Phase 8)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import emotion_recognition as er  # noqa: E402


def test_multilabel_metrics_computation() -> None:
    probs = np.array([[0.9, 0.1] + [0.05] * 24, [0.2, 0.8] + [0.05] * 24], dtype=np.float32)
    targets = np.array([[1, 0] + [0] * 24, [0, 1] + [0] * 24], dtype=np.float32)
    vp = np.array([[7.0, 5.0, 6.0], [3.0, 6.0, 4.0]], dtype=np.float32)
    vt = np.array([[7.0, 5.0, 6.0], [3.0, 6.0, 4.0]], dtype=np.float32)
    hv = np.array([True, True])
    m = er.compute_multilabel_metrics(probs, targets, vp, vt, hv, threshold=0.5)
    assert m["mAP"] == 1.0
    assert m["micro_f1"] == 1.0
    assert m["hamming_loss"] == 0.0
    assert m["vad_mean_mae"] == 0.0
    assert "NOT proof" in str(m["disclaimer"])


def test_single_image_inference_and_saved_outputs() -> None:
    out_dir = PROJECT_ROOT / "results" / "emotion_recognition"
    assert (out_dir / "multilabel_metrics.json").is_file()
    assert (out_dir / "sample_predictions.json").is_file()
    cards = sorted(out_dir.glob("sample_inference_*.png"))
    assert len(cards) >= 4
    img = cv2.imread(str(cards[0]))
    assert img is not None and img.size > 0

    data = json.loads((out_dir / "sample_predictions.json").read_text(encoding="utf-8"))
    assert "NOT proof" in str(data["disclaimer"])
    s0 = data["samples"][0]
    pred = s0["prediction"]
    assert len(pred["top_categories"]) == 6
    assert len(pred["all_category_scores"]) == 26
    for dim in ("valence", "arousal", "dominance"):
        assert 1.0 <= float(pred["vad"][dim]) <= 10.0

    # Verify live CPU fallback single-image call.
    predictor = er.EMOTICPredictor(requested_device="cpu")
    live = predictor.predict_image_file(s0["image_path"], bbox_xyxy=pred["bbox_xyxy"], top_k=5)
    assert len(live["top_categories"]) == 5
    assert "NOT proof" in str(live["disclaimer"])
