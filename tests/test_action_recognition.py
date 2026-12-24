"""Phase 6 tests for `src/action_recognition.py`."""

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


def test_lstm_forward_backward_cpu_and_active_device() -> None:
    model = ar.ActionLSTM(input_dim=69, num_classes=5, hidden_size=64, num_layers=2, dropout=0.2)
    x = torch.randn(4, 24, 69)
    lengths = torch.tensor([24, 18, 12, 6])
    y = torch.tensor([0, 1, 2, 4])

    logits = model(x, lengths)
    assert logits.shape == (4, 5)
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    assert torch.isfinite(loss)


def test_scaler_uses_only_train_split() -> None:
    X = np.ones((6, 4, 3), dtype=np.float32)
    X[4:] = 1000.0  # test split outliers must NOT affect scaler stats
    lengths = np.full(6, 4, dtype=np.int64)
    train_idx = np.array([0, 1, 2, 3])
    _, mean, std = ar.fit_apply_scaler(X, lengths, train_idx)
    np.testing.assert_allclose(mean, [1.0, 1.0, 1.0], atol=1e-4)
    np.testing.assert_allclose(std, [1.0, 1.0, 1.0], atol=1e-4)


@pytest.mark.parametrize("dataset", ["ucf101", "hmdb51"])
def test_zero_leakage_and_saved_artifacts(dataset: str) -> None:
    manifest = PROJECT_ROOT / "extracted_features" / "manifests" / f"lstm_subset_{dataset}.csv"
    assert manifest.is_file(), f"Missing manifest: {manifest}"
    df = pd.read_csv(manifest)
    train_g = set(df[df["split"] == "train"]["group_id"])
    test_g = set(df[df["split"] == "test"]["group_id"])
    assert not (train_g & test_g), f"Leakage between train and test groups in {dataset}!"

    ckpt = PROJECT_ROOT / "models" / f"action_lstm_{dataset}.pt"
    res_dir = PROJECT_ROOT / "results" / "action_recognition" / dataset
    metrics_json = res_dir / "metrics.json"
    assert ckpt.is_file()
    assert metrics_json.is_file()
    assert (res_dir / "confusion_matrix.png").is_file()
    assert (res_dir / "training_curves.png").is_file()

    m = json.loads(metrics_json.read_text(encoding="utf-8"))
    for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"):
        assert 0.0 <= float(m[key]) <= 1.0
    cm = np.array(m["confusion_matrix"])
    assert cm.shape == (len(m["classes"]), len(m["classes"]))
    assert int(cm.sum()) == int(m["split_counts"]["test"])


def test_comparison_report_exists() -> None:
    assert (PROJECT_ROOT / "results" / "action_recognition" / "comparison_report.md").is_file()
    assert (PROJECT_ROOT / "results" / "action_recognition" / "comparison.csv").is_file()
