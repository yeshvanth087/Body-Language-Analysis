"""Phase 7 tests for `src/emotic_preprocessing.py`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import emotic_preprocessing as ep  # noqa: E402


def test_emotic_csv_outputs_and_zero_leakage() -> None:
    out_dir = PROJECT_ROOT / "extracted_features" / "emotic"
    meta_path = out_dir / "emotic_metadata.json"
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    assert meta["missing_images"] == 0
    assert meta["num_categories"] == 26
    assert meta["sample_image_decode_check"]["unreadable"] == 0

    df_all = pd.read_csv(out_dir / "emotic_all.csv")
    df_tr = pd.read_csv(out_dir / "emotic_train.csv")
    df_va = pd.read_csv(out_dir / "emotic_val.csv")
    df_te = pd.read_csv(out_dir / "emotic_test.csv")

    assert len(df_all) == 34320
    # Zero image overlap across cleaned partitions.
    tr_set = set(df_tr["rel_path"])
    va_set = set(df_va["rel_path"])
    te_set = set(df_te["rel_path"])
    assert not (tr_set & va_set), "Train/Val image overlap found in cleaned CSVs!"
    assert not (tr_set & te_set), "Train/Test image overlap found!"
    assert not (va_set & te_set), "Val/Test image overlap found!"

    # All 26 category columns present and binary.
    for col in ep.CATEGORY_COLUMNS:
        assert col in df_all.columns
        assert set(df_all[col].unique()).issubset({0, 1})

    # Clamped bounding boxes valid & within image bounds.
    assert bool(df_all["bbox_valid"].all())
    assert bool((df_all["bbox_x1"] >= 0).all())
    assert bool((df_all["bbox_y1"] >= 0).all())
    assert bool((df_all["bbox_x2"] <= df_all["image_width"]).all())
    assert bool((df_all["bbox_y2"] <= df_all["image_height"]).all())
    assert bool((df_all["bbox_x2"] > df_all["bbox_x1"]).all())
    assert bool((df_all["bbox_y2"] > df_all["bbox_y1"]).all())

    # Valid VAD rows strictly within [1, 10].
    vad_df = df_all[df_all["has_vad"]]
    for col in ("valence", "arousal", "dominance"):
        assert bool((vad_df[col] >= 1.0).all() and (vad_df[col] <= 10.0).all())


def test_crop_and_context_pairs_and_grid() -> None:
    out_dir = PROJECT_ROOT / "extracted_features" / "emotic"
    crops = sorted((out_dir / "sample_crops").glob("*_body.jpg"))
    ctxs = sorted((out_dir / "sample_crops").glob("*_context.jpg"))
    assert len(crops) >= 10 and len(ctxs) == len(crops)
    img_b = cv2.imread(str(crops[0]))
    img_c = cv2.imread(str(ctxs[0]))
    assert img_b.shape == (224, 224, 3)
    assert img_c.shape == (224, 224, 3)

    grid = PROJECT_ROOT / "results" / "emotic_visualizations" / "emotic_samples_grid.jpg"
    assert grid.is_file()
    g_img = cv2.imread(str(grid))
    assert g_img is not None and g_img.size > 0
