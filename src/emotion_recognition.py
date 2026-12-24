"""Phase 8: EMOTIC apparent-emotion recognition, multi-label metrics & single-image inference.

Baseline Resources Note:
  - Local workspace contains CVPR 2017 `Annotations.mat` (MATLAB v5), MATLAB demo
    scripts (`demo.m`, `demo_single.m`, `displayAnnotation*.m`), structure PDF,
    and 23,185 EMOTIC images. No PAMI Python repository or pretrained weights
    were present locally.
  - Architecture follows the canonical EMOTIC dual-stream paradigm (Kosti et al.,
    CVPR 2017 / TPAMI 2019): a **person/body crop stream** + a **scene context
    stream** fused into a shared representation feeding two heads:
      1. 26 multi-label *apparent-emotion* category probabilities
      2. 3 continuous affective dimensions: Valence, Arousal, Dominance (1–10)
  - Adapted for 4 GB VRAM (RTX 3050) using `mobilenet_v3_small` backbones (with
    optional `resnet18`/`resnet50` for full Colab training).

ETHICAL DISCLAIMER:
  Predictions represent *apparent* emotional cues inferred from observable visual
  body/context signals only. They must NOT be treated as proof of a person's
  actual internal emotional state.

Usage:
    # Run multi-label evaluation + single-image inference on 3 EMOTIC test samples:
    .venv\\Scripts\\python.exe src\\emotion_recognition.py --mode demo

    # Single-image inference with optional body bounding box:
    .venv\\Scripts\\python.exe src\\emotion_recognition.py --mode predict ^
        --image datasets\\EMOTIC\\emotic\\emotic\\framesdb\\images\\<file>.jpg ^
        --bbox 100 50 400 380 --top-k 6
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, hamming_loss
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.emotic_emotion import (  # noqa: E402
    EmoticDataset,
    EmoticDualBranchNet,
    preprocess_bgr_to_tensor,
    select_device,
)
from src.emotic_preprocessing import (  # noqa: E402
    CATEGORY_COLUMNS,
    EMOTIC_CATEGORIES,
    clamp_bbox,
)

LOGGER = logging.getLogger("emotion_recognition")

ETHICAL_DISCLAIMER = (
    "NOTE: Apparent-emotion cues from visual/context signals only; "
    "NOT proof of a person's actual internal emotional state."
)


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


def compute_multilabel_metrics(
    cat_probs: np.ndarray,
    cat_targets: np.ndarray,
    vad_preds: np.ndarray,
    vad_targets: np.ndarray,
    has_vad: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Compute EMOTIC multi-label classification + continuous VAD regression metrics."""
    per_cat_ap: Dict[str, float] = {}
    ap_vals: List[float] = []
    for i, name in enumerate(EMOTIC_CATEGORIES):
        yt = cat_targets[:, i]
        if yt.sum() > 0:
            ap = float(average_precision_score(yt, cat_probs[:, i]))
            per_cat_ap[name] = round(ap, 4)
            ap_vals.append(ap)
        else:
            per_cat_ap[name] = 0.0

    m_ap = float(np.mean(ap_vals)) if ap_vals else 0.0
    y_bin = (cat_probs >= threshold).astype(np.int32)
    yt_bin = (cat_targets >= 0.5).astype(np.int32)

    micro_f1 = float(f1_score(yt_bin, y_bin, average="micro", zero_division=0))
    macro_f1 = float(f1_score(yt_bin, y_bin, average="macro", zero_division=0))
    h_loss = float(hamming_loss(yt_bin, y_bin))

    vad_metrics: Dict[str, Dict[str, float]] = {}
    mask = has_vad.astype(bool)
    for j, dim in enumerate(("valence", "arousal", "dominance")):
        if np.any(mask):
            yt = vad_targets[mask, j]
            yp = vad_preds[mask, j]
            mae = float(np.mean(np.abs(yp - yt)))
            rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
            corr = float(np.corrcoef(yt, yp)[0, 1]) if (np.std(yt) > 1e-6 and np.std(yp) > 1e-6) else 0.0
        else:
            mae, rmse, corr = 0.0, 0.0, 0.0
        vad_metrics[dim] = {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "pearson_r": round(corr, 4),
        }

    mean_mae = float(np.mean([vad_metrics[d]["mae"] for d in ("valence", "arousal", "dominance")]))
    return {
        "mAP": round(m_ap, 4),
        "threshold": threshold,
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "hamming_loss": round(h_loss, 4),
        "vad_mean_mae": round(mean_mae, 4),
        "vad": vad_metrics,
        "per_category_ap": per_cat_ap,
        "disclaimer": ETHICAL_DISCLAIMER,
    }


class EMOTICPredictor:
    """Reusable single-image & batch apparent-emotion predictor."""

    def __init__(
        self,
        checkpoint_path: str | Path = PROJECT_ROOT / "models" / "emotic_dual_branch.pt",
        requested_device: str = "auto",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"EMOTIC checkpoint not found: {self.checkpoint_path}. "
                "Run src/emotic_emotion.py first to train and save weights."
            )

        self.device, self.device_info = select_device(min_free_vram_gb=0.5, requested=requested_device)
        ckpt = torch.load(str(self.checkpoint_path), map_location="cpu", weights_only=False)
        self.categories: List[str] = list(ckpt.get("categories", EMOTIC_CATEGORIES))
        self.backbone: str = str(ckpt.get("backbone", "mobilenet_v3_small"))
        self.img_size: int = int(ckpt.get("img_size", 224))

        self.model = EmoticDualBranchNet(
            backbone_name=self.backbone,
            num_categories=len(self.categories),
            freeze_backbone=True,
            pretrained=False,
        )
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        LOGGER.info(
            "Loaded EMOTIC model (%s, img=%d) on device=%s",
            self.backbone, self.img_size, self.device.type,
        )

    def predict_bgr(
        self,
        bgr_image: np.ndarray,
        bbox_xyxy: Optional[Sequence[float]] = None,
        top_k: int = 6,
    ) -> Dict[str, object]:
        """Predict 26 apparent-emotion scores & VAD [1, 10] from an OpenCV BGR image."""
        if bgr_image is None or bgr_image.size == 0:
            raise ValueError("Input image is empty or unreadable.")

        h, w = bgr_image.shape[:2]
        if bbox_xyxy is not None:
            x1, y1, x2, y2, _, valid = clamp_bbox(bbox_xyxy, w, h)
            if not valid:
                x1, y1, x2, y2 = 0, 0, w, h
        else:
            x1, y1, x2, y2 = 0, 0, w, h

        body_crop = bgr_image[y1:y2, x1:x2]
        body_t = preprocess_bgr_to_tensor(body_crop, self.img_size).unsqueeze(0).to(self.device)
        ctx_t = preprocess_bgr_to_tensor(bgr_image, self.img_size).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            if self.device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    cat_logits, vad_pred = self.model(body_t, ctx_t)
            else:
                cat_logits, vad_pred = self.model(body_t, ctx_t)

        probs = torch.sigmoid(cat_logits).squeeze(0).float().cpu().numpy()
        vad = vad_pred.squeeze(0).float().cpu().numpy()

        ranked = sorted(
            ((self.categories[i], float(probs[i])) for i in range(len(self.categories))),
            key=lambda kv: kv[1],
            reverse=True,
        )
        top_predictions = [
            {"category": cat, "confidence": round(score, 4)} for cat, score in ranked[:top_k]
        ]
        all_scores = {cat: round(score, 4) for cat, score in ranked}

        return {
            "bbox_xyxy": [x1, y1, x2, y2],
            "top_categories": top_predictions,
            "all_category_scores": all_scores,
            "vad": {
                "valence": round(float(vad[0]), 3),
                "arousal": round(float(vad[1]), 3),
                "dominance": round(float(vad[2]), 3),
            },
            "disclaimer": ETHICAL_DISCLAIMER,
        }

    def predict_image_file(
        self,
        image_path: str | Path,
        bbox_xyxy: Optional[Sequence[float]] = None,
        top_k: int = 6,
    ) -> Dict[str, object]:
        img_p = Path(image_path)
        img = cv2.imread(str(img_p))
        if img is None:
            raise FileNotFoundError(f"Could not read image file: {img_p}")
        res = self.predict_bgr(img, bbox_xyxy=bbox_xyxy, top_k=top_k)
        res["image_path"] = str(img_p)
        return res


def render_prediction_card(
    bgr_image: np.ndarray,
    prediction: Dict[str, object],
    out_path: Path,
    ground_truth_cats: Optional[Sequence[str]] = None,
    ground_truth_vad: Optional[Sequence[float]] = None,
) -> Path:
    """Save visual card showing context bbox, body crop, top apparent emotions & VAD bars."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x1, y1, x2, y2 = prediction["bbox_xyxy"]  # type: ignore[misc]
    rgb_ctx = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    ctx_draw = rgb_ctx.copy()
    cv2.rectangle(ctx_draw, (x1, y1), (x2, y2), (0, 220, 80), 3)
    rgb_body = rgb_ctx[y1:y2, x1:x2]

    fig = plt.figure(figsize=(12, 4.8))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.25, 0.95, 1.35, 0.85])

    ax_ctx = fig.add_subplot(gs[0, 0])
    ax_ctx.imshow(ctx_draw)
    ax_ctx.set_title("Scene Context + Person BBox", fontsize=10, fontweight="bold")
    ax_ctx.axis("off")

    ax_body = fig.add_subplot(gs[0, 1])
    ax_body.imshow(rgb_body)
    ax_body.set_title("Person Crop", fontsize=10, fontweight="bold")
    ax_body.axis("off")

    # Top apparent-emotion category confidence bars.
    ax_cat = fig.add_subplot(gs[0, 2])
    top_items = list(prediction["top_categories"])  # type: ignore[arg-type]
    names = [it["category"] for it in top_items][::-1]
    scores = [float(it["confidence"]) for it in top_items][::-1]
    colors = [
        "#2e9e5b" if (ground_truth_cats and n in ground_truth_cats) else "#3b7dd8"
        for n in names
    ]
    ax_cat.barh(names, scores, color=colors, alpha=0.9)
    ax_cat.set_xlim(0.0, 1.0)
    ax_cat.set_xlabel("Confidence (sigmoid score)")
    ax_cat.set_title("Top Apparent Emotion Cues", fontsize=10, fontweight="bold")
    for idx, val in enumerate(scores):
        ax_cat.text(min(val + 0.02, 0.91), idx, f"{val:.2f}", va="center", fontsize=8)
    ax_cat.grid(axis="x", alpha=0.3)

    # VAD bars (1-10 scale).
    ax_vad = fig.add_subplot(gs[0, 3])
    vad = prediction["vad"]  # type: ignore[assignment]
    dims = ["V", "A", "D"]
    pred_v = [float(vad["valence"]), float(vad["arousal"]), float(vad["dominance"])]
    pos = np.arange(3)
    ax_vad.bar(pos - 0.16, pred_v, width=0.32, label="Pred", color="#e07a2f")
    if ground_truth_vad is not None and len(ground_truth_vad) == 3:
        ax_vad.bar(pos + 0.16, list(ground_truth_vad), width=0.32, label="GT", color="#4a6fa5")
        ax_vad.legend(fontsize=8)
    ax_vad.set_ylim(0, 10)
    ax_vad.axhline(5.0, color="gray", linestyle="--", linewidth=0.8)
    ax_vad.set_xticks(pos)
    ax_vad.set_xticklabels(dims)
    ax_vad.set_title("VAD (1–10)", fontsize=10, fontweight="bold")
    ax_vad.grid(axis="y", alpha=0.3)

    title_str = "EMOTIC Apparent-Emotion Inference"
    if ground_truth_cats:
        title_str += " | GT: " + ", ".join(list(ground_truth_cats)[:5])
    fig.suptitle(title_str, fontsize=11, fontweight="bold")
    fig.text(0.5, 0.015, ETHICAL_DISCLAIMER, ha="center", fontsize=8, style="italic", color="#444444")
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def evaluate_on_test_csv(
    predictor: EMOTICPredictor,
    test_csv: Path,
    max_samples: int = 1000,
    batch_size: int = 16,
    threshold: float = 0.5,
    seed: int = 42,
) -> Dict[str, object]:
    df = pd.read_csv(test_csv)
    if max_samples > 0 and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=seed).reset_index(drop=True)

    loader = DataLoader(EmoticDataset(df, img_size=predictor.img_size, augment=False), batch_size=batch_size, shuffle=False)
    probs_l, cat_t_l, vad_p_l, vad_t_l, hvad_l = [], [], [], [], []
    with torch.inference_mode():
        for body, ctx, ct, vt, hv in loader:
            body = body.to(predictor.device)
            ctx = ctx.to(predictor.device)
            if predictor.device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits, vp = predictor.model(body, ctx)
            else:
                logits, vp = predictor.model(body, ctx)
            probs_l.append(torch.sigmoid(logits).float().cpu().numpy())
            cat_t_l.append(ct.numpy())
            vad_p_l.append(vp.float().cpu().numpy())
            vad_t_l.append(vt.numpy())
            hvad_l.append(hv.numpy())

    metrics = compute_multilabel_metrics(
        np.concatenate(probs_l),
        np.concatenate(cat_t_l),
        np.concatenate(vad_p_l),
        np.concatenate(vad_t_l),
        np.concatenate(hvad_l),
        threshold=threshold,
    )
    metrics["evaluated_samples"] = int(len(df))
    return metrics


def run_demo(
    checkpoint: Path,
    test_csv: Path,
    out_dir: Path,
    num_samples: int = 4,
    eval_samples: int = 1000,
    top_k: int = 6,
    device: str = "auto",
) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    predictor = EMOTICPredictor(checkpoint_path=checkpoint, requested_device=device)

    metrics = evaluate_on_test_csv(predictor, test_csv, max_samples=eval_samples, threshold=0.5)
    (out_dir / "multilabel_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    LOGGER.info(
        "EMOTIC multi-label eval (%d samples) | mAP=%.4f | micro_F1=%.4f macro_F1=%.4f | hamming=%.4f | VAD_MAE=%.4f",
        metrics["evaluated_samples"], metrics["mAP"], metrics["micro_f1"],
        metrics["macro_f1"], metrics["hamming_loss"], metrics["vad_mean_mae"],
    )

    df = pd.read_csv(test_csv)
    eligible = df[df["has_vad"] & df["has_categories"] & df["bbox_valid"]]
    sample_df = eligible.sample(n=min(num_samples, len(eligible)), random_state=7).reset_index(drop=True)

    sample_outputs: List[Dict[str, object]] = []
    for idx, row in sample_df.iterrows():
        img = cv2.imread(str(row["image_path"]))
        if img is None:
            continue
        bbox = [int(row["bbox_x1"]), int(row["bbox_y1"]), int(row["bbox_x2"]), int(row["bbox_y2"])]
        pred = predictor.predict_bgr(img, bbox_xyxy=bbox, top_k=top_k)
        gt_cats = [c for c in str(row["categories"]).split("|") if c]
        gt_vad = [float(row["valence"]), float(row["arousal"]), float(row["dominance"])]

        card_path = out_dir / f"sample_inference_{idx:02d}.png"
        render_prediction_card(img, pred, card_path, ground_truth_cats=gt_cats, ground_truth_vad=gt_vad)

        top_str = ", ".join(f"{c['category']}({c['confidence']:.2f})" for c in pred["top_categories"])  # type: ignore[union-attr]
        LOGGER.info(
            "Sample %02d | GT=[%s] | Pred=[%s] | VAD pred=%s gt=%s",
            idx, ", ".join(gt_cats[:4]), top_str, pred["vad"], [round(v, 1) for v in gt_vad],
        )
        sample_outputs.append({
            "image_path": str(row["image_path"]),
            "ground_truth_categories": gt_cats,
            "ground_truth_vad": gt_vad,
            "prediction": pred,
            "card_path": str(card_path),
        })

    summary = {"metrics": metrics, "samples": sample_outputs, "disclaimer": ETHICAL_DISCLAIMER}
    (out_dir / "sample_predictions.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info(ETHICAL_DISCLAIMER)
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 8: EMOTIC apparent-emotion recognition & inference.")
    parser.add_argument("--mode", choices=["demo", "predict"], default="demo")
    parser.add_argument("--checkpoint", default="models/emotic_dual_branch.pt")
    parser.add_argument("--test-csv", default="extracted_features/emotic/emotic_test.csv")
    parser.add_argument("--out-dir", default="results/emotion_recognition")
    parser.add_argument("--image", default=None, help="Path to single image for --mode predict.")
    parser.add_argument("--bbox", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"), default=None)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--eval-samples", type=int, default=1000)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    setup_logging(PROJECT_ROOT / "results" / "logs" / "emotion_recognition.log")
    ckpt = Path(args.checkpoint)
    if not ckpt.is_absolute():
        ckpt = PROJECT_ROOT / ckpt
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir

    if args.mode == "predict":
        if not args.image:
            raise SystemExit("--image is required for --mode predict")
        predictor = EMOTICPredictor(checkpoint_path=ckpt, requested_device=args.device)
        img_path = Path(args.image)
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Unreadable image: {img_path}")
        pred = predictor.predict_bgr(img, bbox_xyxy=args.bbox, top_k=args.top_k)
        pred["image_path"] = str(img_path)
        card = render_prediction_card(img, pred, out_dir / f"{img_path.stem}_prediction.png")
        pred["visualization_path"] = str(card)
        print(json.dumps(pred, indent=2))
        return 0

    test_csv = Path(args.test_csv)
    if not test_csv.is_absolute():
        test_csv = PROJECT_ROOT / test_csv
    run_demo(
        checkpoint=ckpt,
        test_csv=test_csv,
        out_dir=out_dir,
        num_samples=args.num_samples,
        eval_samples=args.eval_samples,
        top_k=args.top_k,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
