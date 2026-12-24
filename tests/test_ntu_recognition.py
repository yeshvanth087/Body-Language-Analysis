"""Tests for `src/ntu_recognition.py`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import ntu_recognition as nr  # noqa: E402


def test_ntu_bigru_forward_pass() -> None:
    model = nr.NTUSkeletonBiGRU(input_dim=150, num_classes=10)
    x = torch.randn(4, 48, 150)
    out = model(x)
    assert out.shape == (4, 10)


def test_ntu_saved_artifacts_and_xsub_integrity() -> None:
    ckpt = PROJECT_ROOT / "models" / "ntu_skeleton_net.pt"
    metrics_json = PROJECT_ROOT / "results" / "ntu_recognition" / "metrics.json"
    cm_png = PROJECT_ROOT / "results" / "ntu_recognition" / "confusion_matrix.png"
    assert ckpt.is_file()
    assert metrics_json.is_file()
    assert cm_png.is_file()

    m = json.loads(metrics_json.read_text(encoding="utf-8"))
    assert 0.0 <= float(m["accuracy"]) <= 1.0
    assert 0.0 <= float(m["f1_macro"]) <= 1.0
    cm = np.array(m["confusion_matrix"])
    assert cm.shape == (len(m["classes"]), len(m["classes"]))
    assert int(cm.sum()) == int(m["split_counts"]["test"])
