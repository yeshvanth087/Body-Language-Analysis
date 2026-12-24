"""Phase 7: EMOTIC dataset inspection, CSV conversion, validation & crop preparation.

Reads the original EMOTIC CVPR 2017 `Annotations.mat` (MATLAB v5) and image files
strictly READ-ONLY — never modifies or deletes original dataset files.

Verified `Annotations.mat` structure:
  - Top-level keys: `train` (17,077 imgs), `val` (2,088 imgs), `test` (4,389 imgs)
  - Image fields: `filename`, `folder`, `image_size` (`n_row`, `n_col`),
    `original_database`, `person` (single `mat_struct` or ndarray of structs)
  - Person fields:
      * `body_bbox`: `[x1, y1, x2, y2]` (uint16 in train, float32 in val/test)
      * `annotations_categories` (single struct in train; struct array in val/test)
      * `annotations_continuous` (single struct in train; struct array in val/test)
      * `combined_categories`, `combined_continuous` (val/test only)
      * `gender`, `age`

Key data-quality findings handled explicitly:
  - 383 images overlap between official `train` and `val` splits (0 overlap with `test`).
    `emotic_all.csv` preserves original splits; `emotic_train.csv` excludes the 383
    overlapping images for leak-free training/validation partitions.
  - Some `train` rows have `NaN` VAD values; tracked via `has_vad` flag rather than dropped.
  - ~400 bboxes extend 1–6 px beyond image bounds; original coords are kept alongside
    clamped coords (`x1, y1, x2, y2`) and a `bbox_clipped` flag.

Usage:
    .venv\\Scripts\\python.exe src\\emotic_preprocessing.py --save-samples 12
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import scipy.io as sio
import yaml

LOGGER = logging.getLogger("emotic_preprocessing")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Exact 26 emotion categories verified from Annotations.mat (alphabetical order).
EMOTIC_CATEGORIES: Tuple[str, ...] = (
    "Affection",
    "Anger",
    "Annoyance",
    "Anticipation",
    "Aversion",
    "Confidence",
    "Disapproval",
    "Disconnection",
    "Disquietment",
    "Doubt/Confusion",
    "Embarrassment",
    "Engagement",
    "Esteem",
    "Excitement",
    "Fatigue",
    "Fear",
    "Happiness",
    "Pain",
    "Peace",
    "Pleasure",
    "Sadness",
    "Sensitivity",
    "Suffering",
    "Surprise",
    "Sympathy",
    "Yearning",
)

CAT_TO_COL: Dict[str, str] = {
    cat: "cat_" + cat.lower().replace("/", "_") for cat in EMOTIC_CATEGORIES
}
CATEGORY_COLUMNS: Tuple[str, ...] = tuple(CAT_TO_COL[c] for c in EMOTIC_CATEGORIES)


def setup_logging(log_file: Optional[Path] = None) -> logging.Logger:
    LOGGER.setLevel(logging.INFO)
    if LOGGER.handlers:
        return LOGGER
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    LOGGER.addHandler(console)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        LOGGER.addHandler(fh)
    return LOGGER


def load_config(config_path: str | Path) -> Dict[str, object]:
    with Path(config_path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _as_list(value: object) -> List[object]:
    """Normalize MATLAB squeezed singleton vs ndarray struct arrays into a Python list."""
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return []
        if value.ndim == 0:
            return [value.item()]
        return list(value.flat)
    return [value]


def _extract_category_names(raw: object) -> List[str]:
    """Extract clean list of emotion category strings from MATLAB squeezed cell array."""
    if raw is None:
        return []
    if isinstance(raw, str):
        s = raw.strip()
        return [s] if s else []
    if isinstance(raw, np.ndarray):
        if raw.size == 0:
            return []
        if raw.ndim == 0:
            return _extract_category_names(raw.item())
        out: List[str] = []
        for elem in raw.flat:
            out.extend(_extract_category_names(elem))
        return out
    s = str(raw).strip()
    return [s] if s else []


def _parse_vad(struct_obj: object) -> Tuple[Optional[float], Optional[float], Optional[float], bool]:
    """Return `(valence, arousal, dominance, has_vad)` handling NaN/empty gracefully."""
    vals: List[Optional[float]] = []
    valid = True
    for key in ("valence", "arousal", "dominance"):
        raw = getattr(struct_obj, key, None)
        if isinstance(raw, (int, float, np.number)) and np.isfinite(float(raw)):
            v = float(raw)
            if 1.0 <= v <= 10.0:
                vals.append(round(v, 4))
            else:
                vals.append(None)
                valid = False
        else:
            vals.append(None)
            valid = False
    return vals[0], vals[1], vals[2], valid


def clamp_bbox(
    bbox: Sequence[float], img_w: int, img_h: int
) -> Tuple[int, int, int, int, bool, bool]:
    """Clamp `[x1, y1, x2, y2]` into image bounds; return `(x1, y1, x2, y2, clipped, valid)`."""
    if len(bbox) != 4 or not all(np.isfinite(v) for v in bbox):
        return 0, 0, 0, 0, False, False

    ox1, oy1, ox2, oy2 = [float(v) for v in bbox]
    clipped = (ox1 < 0) or (oy1 < 0) or (ox2 > img_w) or (oy2 > img_h)
    x1 = int(max(0, min(img_w - 1, np.floor(ox1))))
    y1 = int(max(0, min(img_h - 1, np.floor(oy1))))
    x2 = int(max(0, min(img_w, np.ceil(ox2))))
    y2 = int(max(0, min(img_h, np.ceil(oy2))))
    valid = (x2 > x1) and (y2 > y1)
    return x1, y1, x2, y2, clipped, valid


def parse_annotations_mat(
    annotations_mat: Path,
    images_root: Path,
    check_file_exists: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Parse EMOTIC `Annotations.mat` into a flat per-person DataFrame + audit report."""
    if not annotations_mat.is_file():
        raise FileNotFoundError(f"Annotations.mat not found: {annotations_mat}")
    if not images_root.is_dir():
        raise FileNotFoundError(f"EMOTIC images directory not found: {images_root}")

    LOGGER.info("Loading %s ...", annotations_mat)
    mat = sio.loadmat(str(annotations_mat), struct_as_record=False, squeeze_me=True)

    rows: List[Dict[str, object]] = []
    missing_images = 0
    clipped_bboxes = 0
    invalid_bboxes = 0
    missing_vad_rows = 0
    empty_cat_rows = 0
    seen_images_by_split: Dict[str, set] = {}

    for split in ("train", "val", "test"):
        if split not in mat:
            raise KeyError(f"Expected split '{split}' missing in Annotations.mat")
        arr = mat[split]
        seen_set = set()
        LOGGER.info("Parsing split '%s' (%d image entries) ...", split, len(arr))

        for img_idx, img_obj in enumerate(arr):
            filename = str(img_obj.filename).strip()
            folder = str(img_obj.folder).strip().replace("\\", "/")
            rel_path = f"{folder}/{filename}"
            full_path = images_root / folder / filename
            seen_set.add(rel_path)

            exists = full_path.is_file() if check_file_exists else True
            if not exists:
                missing_images += 1

            img_w = int(img_obj.image_size.n_col)
            img_h = int(img_obj.image_size.n_row)
            orig_db = str(getattr(img_obj.original_database, "name", "")).strip()

            persons = _as_list(img_obj.person)
            for p_idx, p_obj in enumerate(persons):
                raw_bb = np.asarray(p_obj.body_bbox, dtype=np.float32).ravel().tolist()
                x1, y1, x2, y2, was_clipped, bb_valid = clamp_bbox(raw_bb, img_w, img_h)
                if was_clipped:
                    clipped_bboxes += 1
                if not bb_valid:
                    invalid_bboxes += 1

                if split == "train":
                    cat_structs = _as_list(p_obj.annotations_categories)
                    cont_structs = _as_list(p_obj.annotations_continuous)
                    cats = _extract_category_names(p_obj.annotations_categories.categories)
                    val, aro, dom, has_vad = _parse_vad(p_obj.annotations_continuous)
                else:
                    cat_structs = _as_list(p_obj.annotations_categories)
                    cont_structs = _as_list(p_obj.annotations_continuous)
                    cats = _extract_category_names(p_obj.combined_categories)
                    val, aro, dom, has_vad = _parse_vad(p_obj.combined_continuous)

                if not has_vad:
                    missing_vad_rows += 1
                unique_cats = sorted({c for c in cats if c in CAT_TO_COL})
                if not unique_cats:
                    empty_cat_rows += 1

                row: Dict[str, object] = {
                    "official_split": split,
                    "image_idx": img_idx,
                    "person_idx": p_idx,
                    "folder": folder,
                    "filename": filename,
                    "rel_path": rel_path,
                    "image_path": str(full_path),
                    "image_exists": exists,
                    "original_database": orig_db,
                    "image_width": img_w,
                    "image_height": img_h,
                    "bbox_x1_orig": raw_bb[0] if len(raw_bb) == 4 else np.nan,
                    "bbox_y1_orig": raw_bb[1] if len(raw_bb) == 4 else np.nan,
                    "bbox_x2_orig": raw_bb[2] if len(raw_bb) == 4 else np.nan,
                    "bbox_y2_orig": raw_bb[3] if len(raw_bb) == 4 else np.nan,
                    "bbox_x1": x1,
                    "bbox_y1": y1,
                    "bbox_x2": x2,
                    "bbox_y2": y2,
                    "bbox_w": x2 - x1,
                    "bbox_h": y2 - y1,
                    "bbox_clipped": was_clipped,
                    "bbox_valid": bb_valid,
                    "gender": str(getattr(p_obj, "gender", "")).strip(),
                    "age": str(getattr(p_obj, "age", "")).strip(),
                    "num_annotators_cat": len(cat_structs),
                    "num_annotators_cont": len(cont_structs),
                    "num_categories": len(unique_cats),
                    "categories": "|".join(unique_cats),
                    "has_categories": len(unique_cats) > 0,
                    "valence": val,
                    "arousal": aro,
                    "dominance": dom,
                    "has_vad": has_vad,
                }
                cat_set = set(unique_cats)
                for cat_name in EMOTIC_CATEGORIES:
                    row[CAT_TO_COL[cat_name]] = 1 if cat_name in cat_set else 0

                rows.append(row)

        seen_images_by_split[split] = seen_set

    df = pd.DataFrame(rows)
    tv_overlap = seen_images_by_split["train"] & seen_images_by_split["val"]
    tt_overlap = seen_images_by_split["train"] & seen_images_by_split["test"]
    vt_overlap = seen_images_by_split["val"] & seen_images_by_split["test"]

    category_counts = {c: int(df[CAT_TO_COL[c]].sum()) for c in EMOTIC_CATEGORIES}
    metadata: Dict[str, object] = {
        "annotations_mat": str(annotations_mat),
        "images_root": str(images_root),
        "total_person_rows": int(len(df)),
        "unique_images_total": int(df["rel_path"].nunique()),
        "official_split_images": {k: len(v) for k, v in seen_images_by_split.items()},
        "official_split_persons": {
            s: int((df["official_split"] == s).sum()) for s in ("train", "val", "test")
        },
        "overlap_train_val_images": len(tv_overlap),
        "overlap_train_test_images": len(tt_overlap),
        "overlap_val_test_images": len(vt_overlap),
        "missing_images": missing_images,
        "clipped_bboxes": clipped_bboxes,
        "invalid_bboxes": invalid_bboxes,
        "missing_vad_rows": missing_vad_rows,
        "empty_category_rows": empty_cat_rows,
        "num_categories": len(EMOTIC_CATEGORIES),
        "categories": list(EMOTIC_CATEGORIES),
        "category_counts": category_counts,
        "gender_counts": {k: int(v) for k, v in df["gender"].value_counts().items()},
        "age_counts": {k: int(v) for k, v in df["age"].value_counts().items()},
        "database_counts": {k: int(v) for k, v in df["original_database"].value_counts().items()},
        "vad_summary": {
            col: {
                "mean": round(float(df[col].dropna().mean()), 3),
                "std": round(float(df[col].dropna().std()), 3),
                "min": round(float(df[col].dropna().min()), 3),
                "max": round(float(df[col].dropna().max()), 3),
            }
            for col in ("valence", "arousal", "dominance")
        },
        "pami_resources_status": (
            "Local workspace contains CVPR 2017 Annotations.mat and MATLAB demo scripts "
            "plus 23,185 EMOTIC images. No PAMI Python repository or pretrained weights found."
        ),
    }
    return df, metadata


def extract_body_and_context(
    bgr_image: np.ndarray,
    bbox_xyxy: Tuple[int, int, int, int],
    body_size: Tuple[int, int] = (224, 224),
    context_size: Tuple[int, int] = (224, 224),
) -> Tuple[np.ndarray, np.ndarray]:
    """Prepare aligned `(body_crop, context_image)` arrays for dual-branch EMOTIC models."""
    h, w = bgr_image.shape[:2]
    x1, y1, x2, y2, _, valid = clamp_bbox(bbox_xyxy, w, h)
    if not valid:
        body_crop = bgr_image
    else:
        body_crop = bgr_image[y1:y2, x1:x2]
    body_resized = cv2.resize(body_crop, body_size, interpolation=cv2.INTER_AREA)
    context_resized = cv2.resize(bgr_image, context_size, interpolation=cv2.INTER_AREA)
    return body_resized, context_resized


def validate_sample_images(df: pd.DataFrame, sample_size: int = 120, seed: int = 42) -> Dict[str, object]:
    """Decode a stratified sample of EMOTIC images and check actual dimensions vs annotations."""
    sample = df.sample(n=min(sample_size, len(df)), random_state=seed)
    unreadable = 0
    dim_mismatches = 0
    for _, row in sample.iterrows():
        img = cv2.imread(str(row["image_path"]))
        if img is None or img.size == 0:
            unreadable += 1
            continue
        ah, aw = img.shape[:2]
        if aw != int(row["image_width"]) or ah != int(row["image_height"]):
            dim_mismatches += 1
    return {
        "checked": int(len(sample)),
        "unreadable": unreadable,
        "dimension_mismatches": dim_mismatches,
    }


def save_sample_crops_and_grid(
    df: pd.DataFrame,
    crops_dir: Path,
    grid_path: Path,
    num_samples: int = 12,
    size_wh: Tuple[int, int] = (224, 224),
    seed: int = 42,
) -> None:
    """Save a small sample of body+context pairs and a visual verification contact sheet."""
    crops_dir.mkdir(parents=True, exist_ok=True)
    grid_path.parent.mkdir(parents=True, exist_ok=True)
    for stale in crops_dir.glob("*.jpg"):
        stale.unlink()

    eligible = df[df["bbox_valid"] & df["has_vad"] & df["has_categories"]]
    sample = eligible.sample(n=min(num_samples, len(eligible)), random_state=seed).reset_index(drop=True)

    pairs: List[np.ndarray] = []
    for idx, row in sample.iterrows():
        img = cv2.imread(str(row["image_path"]))
        if img is None:
            continue
        bbox = (int(row["bbox_x1"]), int(row["bbox_y1"]), int(row["bbox_x2"]), int(row["bbox_y2"]))
        body, ctx = extract_body_and_context(img, bbox, body_size=size_wh, context_size=size_wh)

        # Draw bbox on context tile for visual audit.
        ctx_annotated = img.copy()
        cv2.rectangle(ctx_annotated, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 3)
        ctx_annotated = cv2.resize(ctx_annotated, size_wh, interpolation=cv2.INTER_AREA)

        cv2.imwrite(str(crops_dir / f"sample_{idx:02d}_body.jpg"), body)
        cv2.imwrite(str(crops_dir / f"sample_{idx:02d}_context.jpg"), ctx)

        pair = np.hstack([ctx_annotated, body])
        cats_short = str(row["categories"]).replace("|", ", ")[:44]
        vad_txt = f"V={row['valence']:.1f} A={row['arousal']:.1f} D={row['dominance']:.1f}"
        cv2.rectangle(pair, (0, pair.shape[0] - 34), (pair.shape[1], pair.shape[0]), (20, 20, 20), -1)
        cv2.putText(pair, f"[{row['official_split']}] {cats_short}", (6, pair.shape[0] - 19), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(pair, vad_txt, (6, pair.shape[0] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (120, 255, 160), 1, cv2.LINE_AA)
        pairs.append(pair)

    if pairs:
        cols = 2
        rows = (len(pairs) + cols - 1) // cols
        ph, pw = pairs[0].shape[:2]
        grid = np.zeros((rows * ph, cols * pw, 3), dtype=np.uint8)
        for k, tile in enumerate(pairs):
            r, c = divmod(k, cols)
            grid[r * ph : (r + 1) * ph, c * pw : (c + 1) * pw] = tile
        cv2.imwrite(str(grid_path), grid)
        LOGGER.info("Saved EMOTIC crop verification grid (%d pairs) -> %s", len(pairs), grid_path)


def export_emotic_dataset(
    config: Dict[str, object],
    project_root: Path,
    save_samples: int = 12,
) -> Dict[str, object]:
    """Full Phase 7 preprocessing run: parse, validate, split leak-free CSVs, sample crops."""
    emo_cfg = config["datasets"]["emotic"]  # type: ignore[index]
    annotations_mat = project_root / emo_cfg["annotations_mat"]
    images_root = project_root / emo_cfg["images_dir"]
    out_dir = project_root / emo_cfg["output_dir"]
    viz_dir = project_root / "results" / "emotic_visualizations"
    out_dir.mkdir(parents=True, exist_ok=True)

    df, metadata = parse_annotations_mat(annotations_mat, images_root, check_file_exists=True)

    # Create leak-free train/val/test CSV partitions.
    val_df = df[df["official_split"] == "val"].copy().reset_index(drop=True)
    test_df = df[df["official_split"] == "test"].copy().reset_index(drop=True)
    val_images = set(val_df["rel_path"].tolist())
    raw_train_df = df[df["official_split"] == "train"].copy()
    clean_train_df = raw_train_df[~raw_train_df["rel_path"].isin(val_images)].reset_index(drop=True)
    removed_overlap_rows = int(len(raw_train_df) - len(clean_train_df))

    all_csv = out_dir / "emotic_all.csv"
    train_csv = out_dir / "emotic_train.csv"
    val_csv = out_dir / "emotic_val.csv"
    test_csv = out_dir / "emotic_test.csv"
    df.to_csv(all_csv, index=False)
    clean_train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    img_check = validate_sample_images(df, sample_size=120, seed=42)
    metadata["clean_partition_rows"] = {
        "train": int(len(clean_train_df)),
        "val": int(len(val_df)),
        "test": int(len(test_df)),
        "removed_train_val_overlap_rows": removed_overlap_rows,
    }
    metadata["sample_image_decode_check"] = img_check
    metadata["output_csvs"] = {
        "all": str(all_csv),
        "train": str(train_csv),
        "val": str(val_csv),
        "test": str(test_csv),
    }

    meta_json = out_dir / "emotic_metadata.json"
    meta_json.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if save_samples > 0:
        save_sample_crops_and_grid(
            clean_train_df,
            crops_dir=out_dir / "sample_crops",
            grid_path=viz_dir / "emotic_samples_grid.jpg",
            num_samples=save_samples,
        )

    LOGGER.info(
        "EMOTIC CSV export complete | all=%d train(clean)=%d val=%d test=%d | overlap_removed=%d | missing_imgs=%d | clipped_bb=%d | missing_vad=%d",
        len(df), len(clean_train_df), len(val_df), len(test_df),
        removed_overlap_rows, metadata["missing_images"], metadata["clipped_bboxes"], metadata["missing_vad_rows"],
    )
    LOGGER.info("Sample decode check: %s", img_check)
    return metadata


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 7: Preprocess EMOTIC Annotations.mat into CSV partitions.")
    parser.add_argument("--config", default="configs/dataset_paths.yaml")
    parser.add_argument("--save-samples", type=int, default=12, help="Number of sample body+context pairs to save.")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    cfg = load_config(PROJECT_ROOT / args.config)
    log_file = PROJECT_ROOT / cfg["outputs"]["logs_dir"] / "emotic_preprocessing.log"  # type: ignore[index]
    setup_logging(log_file=log_file)
    export_emotic_dataset(cfg, PROJECT_ROOT, save_samples=args.save_samples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
