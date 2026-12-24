"""Tests for `src/emotic_emotion.py`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import emotic_emotion as ee  # noqa: E402


def test_dual_branch_forward_shapes() -> None:
    model = ee.EmoticDualBranchNet(
        backbone_name="mobilenet_v3_small",
        num_categories=26,
        freeze_backbone=True,
        pretrained=False,
    )
    body = torch.randn(2, 3, 224, 224)
    ctx = torch.randn(2, 3, 224, 224)
    cat_logits, vad_pred = model(body, ctx)
    assert cat_logits.shape == (2, 26)
    assert vad_pred.shape == (2, 3)
    assert bool((vad_pred >= 1.0).all() and (vad_pred <= 10.0).all())


def test_saved_emotic_checkpoint_and_metrics() -> None:
    ckpt = PROJECT_ROOT / "models" / "emotic_dual_branch.pt"
    metrics_json = PROJECT_ROOT / "results" / "emotic" / "metrics.json"
    assert ckpt.is_file()
    assert metrics_json.is_file()
    assert (PROJECT_ROOT / "results" / "emotic" / "training_curves.png").is_file()
    assert (PROJECT_ROOT / "results" / "emotic" / "per_category_ap.png").is_file()

    report = json.loads(metrics_json.read_text(encoding="utf-8"))
    tm = report["test_metrics"]
    assert 0.0 <= float(tm["mAP"]) <= 1.0
    assert len(tm["per_category_ap"]) == 26
    for k in ("valence", "arousal", "dominance"):
        assert 0.0 <= float(tm["vad"][k]["mae"]) <= 9.0
