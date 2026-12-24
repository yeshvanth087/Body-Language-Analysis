"""Phase 9: Integrated multi-modal Body Language Analysis pipeline.

Connects action recognition (MediaPipe Pose -> body features -> UCF101 & HMDB51
LSTMs) and apparent-emotion recognition (person bbox -> EMOTIC body+context
dual-branch network) while keeping action and emotion outputs strictly separate.

Key design guarantees:
  - Training-aligned action sampling: uniformly samples `lstm_target_frames` (24)
    with matching `dt_sec = (raw_frames / 24) / fps` for the LSTM branch so
    velocity/displacement/energy features match `prepare_action_subset.py` scaling.
  - Person identification for EMOTIC: derives a padded `[x1, y1, x2, y2]` bounding
    box from visible MediaPipe pose landmarks to build `(body_crop, context_image)`.
  - Temporal aggregation across frames: computes mean, std, and max confidence
    scores across sampled frames where a person was detected.
  - Separate results: action predictions and apparent-emotion predictions are
    reported in distinct sections with confidence scores — never fused into a
    single label.
  - Combined outputs per video:
      * `combined_report.json`
      * `combined_report.md`
      * `combined_summary.png`
      * `timeline.csv` (pose & movement time series)
      * `emotion_timeline.csv` (per-sampled-frame EMOTIC scores & VAD)
      * `<stem>_analyzed.mp4` (annotated video overlay)

ETHICAL BOUNDARY:
  Outputs describe observable movement/action classes and apparent-emotion
  visual cues only. This system does NOT infer personality, honesty/deception,
  actual internal emotional states, or psychological/medical conditions.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import action_recognition as ar  # noqa: E402
from src import emotion_recognition as er  # noqa: E402
from src import feature_extraction as fe  # noqa: E402
from src import interaction_features as ife  # noqa: E402
from src import pose_detection as pd_mod  # noqa: E402

LOGGER = logging.getLogger("body_language_pipeline")

INTEGRATION_DISCLAIMER = (
    "DISCLAIMER: Action labels and apparent-emotion cues are inferred strictly from "
    "observable visual/pose/context signals with model confidence scores. "
    "This system does NOT infer personality, honesty/deception, actual internal "
    "emotional states, or psychological/medical conditions."
)


def _load_lstm_checkpoint(ckpt_path: Path, device: torch.device) -> Optional[Dict[str, object]]:
    if not ckpt_path.is_file():
        LOGGER.warning("Action LSTM checkpoint not found: %s", ckpt_path)
        return None
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    hp = ckpt["hyperparams"]
    feat_names = list(ckpt["feature_names"])
    scaler_mean = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
    scaler_std = np.asarray(ckpt["scaler_std"], dtype=np.float32)
    input_dim = int(hp["input_dim"])
    if not (len(feat_names) == input_dim == len(scaler_mean) == len(scaler_std)):
        raise ValueError(
            f"Checkpoint schema mismatch in {ckpt_path.name}: input_dim={input_dim}, "
            f"feature_names={len(feat_names)}, scaler_mean={len(scaler_mean)}, scaler_std={len(scaler_std)}"
        )
    # Derive interaction requirement directly from the authoritative feature_names schema
    # (never rely solely on an optional metadata boolean).
    requires_interactions = bool(ckpt.get("with_interactions", False)) or ife.schema_requires_interactions(feat_names)
    model = ar.build_action_model(
        arch=str(hp.get("arch", "lstm")),
        input_dim=input_dim,
        num_classes=int(hp["num_classes"]),
        hidden_size=int(hp["hidden_size"]),
        num_layers=int(hp["num_layers"]),
        dropout=float(hp["dropout"]),
        bidirectional=bool(hp.get("bidirectional", True)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return {
        "model": model,
        "arch": str(hp.get("arch", "lstm")),
        "classes": list(ckpt["classes"]),
        "feature_names": feat_names,
        "scaler_mean": scaler_mean,
        "scaler_std": scaler_std,
        "seq_len": int(hp["seq_len"]),
        "temperature": float(ckpt.get("temperature", 1.0)),
        "val_energy_p95": ckpt.get("val_energy_p95"),
        "preprocess_mode": str(ckpt.get("preprocess_mode", "squash")),
        "with_interactions": requires_interactions,
    }


def _evaluate_action_uncertainty(
    probs: np.ndarray,
    scaled_logits: np.ndarray,
    dataset_name: str,
    pose_detection_rate: float,
    two_person_ratio: float = 0.0,
    close_contact_ratio: float = 0.0,
    has_hug_class: bool = False,
    val_energy_p95: Optional[float] = None,
) -> Dict[str, object]:
    """Compute validation-calibrated OOD & uncertainty diagnostics (never alters labels)."""
    k = max(len(probs), 2)
    sorted_p = np.sort(probs)[::-1]
    max_p = float(sorted_p[0])
    margin = float(sorted_p[0] - sorted_p[1]) if len(sorted_p) > 1 else max_p
    norm_ent = float(-(probs * np.log(np.clip(probs, 1e-8, 1.0))).sum() / np.log(k))
    # Energy score E(x) = -logsumexp(logits / T) (higher => less in-distribution support).
    max_l = float(np.max(scaled_logits))
    energy = float(-(max_l + np.log(np.sum(np.exp(scaled_logits - max_l)))))
    energy_thr = float(val_energy_p95) if val_energy_p95 is not None else -3.35

    reasons: List[str] = []
    if pose_detection_rate < 0.25:
        reasons.append(f"Low pose coverage ({pose_detection_rate * 100:.0f}%).")
    if max_p < 0.50:
        reasons.append(f"Low top confidence ({max_p * 100:.1f}%).")
    if margin < 0.15:
        reasons.append(f"Top two classes are too close (margin {margin * 100:.1f}%).")
    if norm_ent > 0.62:
        reasons.append(f"High prediction entropy ({norm_ent:.2f}).")
    if dataset_name == "ucf101" and energy > energy_thr:
        reasons.append(f"Out-of-distribution energy score ({energy:.2f} > {energy_thr:.2f}).")
    if not has_hug_class and two_person_ratio >= 0.25 and close_contact_ratio >= 0.20:
        reasons.append("Close two-person interaction detected (not covered by this single-person subset).")

    uncertain = len(reasons) > 0
    return {
        "uncertain": uncertain,
        "status": (
            "Action not confidently recognised."
            if uncertain
            else "Supported class prediction"
        ),
        "max_confidence": round(max_p, 4),
        "margin": round(margin, 4),
        "normalized_entropy": round(norm_ent, 4),
        "energy": round(energy, 3),
        "energy_threshold": round(energy_thr, 3),
        "reasons": reasons,
    }


def _predict_lstm_action_with_diagnostics(
    bundle: Dict[str, object],
    frame_df: pd.DataFrame,
    device: torch.device,
    top_k: int = 5,
    dataset_name: str = "unknown",
    max_persons_detected: int = 0,
) -> Tuple[List[Dict[str, object]], np.ndarray, np.ndarray]:
    feat_names: List[str] = bundle["feature_names"]  # type: ignore[assignment]
    seq_len: int = int(bundle["seq_len"])  # type: ignore[arg-type]
    mean: np.ndarray = bundle["scaler_mean"]  # type: ignore[assignment]
    std: np.ndarray = bundle["scaler_std"]  # type: ignore[assignment]
    classes: List[str] = bundle["classes"]  # type: ignore[assignment]
    model: torch.nn.Module = bundle["model"]  # type: ignore[assignment]
    temperature: float = max(0.1, float(bundle.get("temperature", 1.0)))  # type: ignore[arg-type]

    expected_inter = [c for c in ife.INTERACTION_FEATURE_COLUMNS if c in feat_names]
    missing_inter = [c for c in expected_inter if c not in frame_df.columns]
    dtype_summary = {str(k): int(v) for k, v in frame_df.dtypes.value_counts().items()}
    LOGGER.info(
        "[%s] Pre-inference schema check | df_shape=%s | avail_cols=%d | expected_cols=%d | "
        "expected_inter=%d | missing_inter=%s | dtypes=%s | max_persons=%d",
        dataset_name,
        tuple(frame_df.shape),
        len(frame_df.columns),
        len(feat_names),
        len(expected_inter),
        missing_inter,
        dtype_summary,
        max_persons_detected,
    )
    if missing_inter:
        LOGGER.error(
            "[%s] Missing interaction columns! available=%s",
            dataset_name,
            list(frame_df.columns),
        )

    mat = ife.validate_feature_dataframe(frame_df, feat_names)
    fixed, valid_len = ar.pad_or_resample_sequence(mat, seq_len)
    if valid_len > 0:
        fixed[:valid_len] = np.clip((fixed[:valid_len] - mean) / std, -8.0, 8.0)

    x_t = torch.from_numpy(fixed).unsqueeze(0).to(device)
    l_t = torch.tensor([valid_len], dtype=torch.long, device=device)
    with torch.inference_mode():
        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(x_t, l_t)
        else:
            logits = model(x_t, l_t)
        scaled_logits_t = logits.float() / temperature
        probs = torch.softmax(scaled_logits_t, dim=1).squeeze(0).cpu().numpy()
        scaled_logits = scaled_logits_t.squeeze(0).cpu().numpy()

    ranked = sorted(
        ((classes[i], float(probs[i])) for i in range(len(classes))),
        key=lambda kv: kv[1],
        reverse=True,
    )
    preds = [{"label": lbl, "confidence": round(score, 4)} for lbl, score in ranked[:top_k]]
    return preds, probs, scaled_logits


def _predict_lstm_action(
    bundle: Dict[str, object],
    frame_df: pd.DataFrame,
    device: torch.device,
    top_k: int = 5,
) -> List[Dict[str, object]]:
    preds, _, _ = _predict_lstm_action_with_diagnostics(bundle, frame_df, device, top_k=top_k)
    return preds


def _derive_bbox_from_landmarks(
    frame_res: pd_mod.PoseFrameResult, img_w: int, img_h: int, pad_ratio: float = 0.15
) -> Optional[List[int]]:
    """Compute a padded `[x1, y1, x2, y2]` person bounding box from visible landmarks."""
    if not frame_res.detected:
        return None
    lms = frame_res.landmarks
    vis = lms[:, 3] >= 0.3
    if int(vis.sum()) < 4:
        return None
    xs = lms[vis, 0] * img_w
    ys = lms[vis, 1] * img_h
    x1, x2 = float(xs.min()), float(xs.max())
    y1, y2 = float(ys.min()), float(ys.max())
    pw = max(10.0, (x2 - x1) * pad_ratio)
    ph = max(10.0, (y2 - y1) * pad_ratio)
    bx1 = max(0, int(round(x1 - pw)))
    by1 = max(0, int(round(y1 - ph)))
    bx2 = min(img_w, int(round(x2 + pw)))
    by2 = min(img_h, int(round(y2 + ph)))
    if bx2 <= bx1 + 8 or by2 <= by1 + 8:
        return None
    return [bx1, by1, bx2, by2]


def _unletterbox_pose_result(
    frame_res: pd_mod.PoseFrameResult, orig_w: int, orig_h: int, size: int = 224
) -> pd_mod.PoseFrameResult:
    """Map letterboxed square normalized `(x, y)` landmarks back to original image `[0, 1]`."""
    if not frame_res.detected or orig_w <= 0 or orig_h <= 0:
        return frame_res
    scale = float(size) / float(max(orig_w, orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    x_off = (size - new_w) // 2
    y_off = (size - new_h) // 2

    unpadded = frame_res.landmarks.copy()
    unpadded[:, 0] = np.clip((unpadded[:, 0] * size - x_off) / float(new_w), 0.0, 1.0)
    unpadded[:, 1] = np.clip((unpadded[:, 1] * size - y_off) / float(new_h), 0.0, 1.0)
    return pd_mod.PoseFrameResult(
        frame_index=frame_res.frame_index,
        frame_name=frame_res.frame_name,
        frame_path=frame_res.frame_path,
        detected=frame_res.detected,
        landmarks=unpadded,
        world_landmarks=frame_res.world_landmarks,
    )


def _summarize_posture_cues(frame_df: pd.DataFrame, detection_rate: float) -> Dict[str, object]:
    """Summarize posture & movement strictly from valid detected frames (no zero-pad bias)."""
    if frame_df.empty or detection_rate == 0.0:
        return {
            "posture_label": "No person detected",
            "mean_torso_inclination_deg": 0.0,
            "mean_body_speed": 0.0,
            "mean_wrist_wrist_dist": 0.0,
            "hand_to_face_ratio": 0.0,
            "movement_level": "unknown",
            "detected_frames": 0,
            "valid_speed_frames": 0,
        }

    if "is_detected" in frame_df.columns:
        det_mask = frame_df["is_detected"].to_numpy(dtype=np.float32) > 0.5
    else:
        det_mask = np.ones(len(frame_df), dtype=bool)

    det_df = frame_df.loc[det_mask]
    det_count = int(det_mask.sum())
    if det_df.empty:
        return {
            "posture_label": "No person detected",
            "mean_torso_inclination_deg": 0.0,
            "mean_body_speed": 0.0,
            "mean_wrist_wrist_dist": 0.0,
            "hand_to_face_ratio": 0.0,
            "movement_level": "unknown",
            "detected_frames": 0,
            "valid_speed_frames": 0,
        }

    inc = float(det_df["torso_inclination_deg"].mean())
    ww = float(det_df["dist_wrist_wrist"].mean())
    h2f = float(((det_df["dist_l_wrist_nose"] < 0.6) | (det_df["dist_r_wrist_nose"] < 0.6)).mean())

    # Compute speed strictly over consecutive detected frame pairs (excludes frame 0 dummy 0.0
    # and excludes linearly interpolated missing-frame gaps).
    if len(det_mask) > 1:
        consec_det = np.zeros(len(det_mask), dtype=bool)
        consec_det[1:] = det_mask[1:] & det_mask[:-1]
    else:
        consec_det = np.zeros(len(det_mask), dtype=bool)
    valid_speed_count = int(consec_det.sum())
    if valid_speed_count > 0:
        spd = float(frame_df.loc[consec_det, "body_speed_mean"].mean())
        movement = "Low / calm" if spd < 1.0 else ("Moderate" if spd < 2.8 else "High / dynamic")
    else:
        spd = 0.0
        movement = "insufficient frames"

    posture = "Upright posture" if inc < 20.0 else ("Forward/tilted lean" if inc < 45.0 else "Strong bend/crouch")
    return {
        "posture_label": posture,
        "mean_torso_inclination_deg": round(inc, 2),
        "mean_body_speed": round(spd, 3),
        "mean_wrist_wrist_dist": round(ww, 3),
        "hand_to_face_ratio": round(h2f, 3),
        "movement_level": movement,
        "detected_frames": det_count,
        "valid_speed_frames": valid_speed_count,
    }


def _decode_video_uniform_and_display(
    vpath: Path,
    lstm_target_frames: int = 24,
    frame_interval: int = 3,
    max_display_frames: int = 48,
    max_display_width: int = 960,
) -> Tuple[List[np.ndarray], List[int], List[np.ndarray], float, int, int, int]:
    """Stream video read-only keeping only sampled frames in memory (cloud RAM-safe).

    Display frames are capped at `max_display_width` and LSTM frames are resized
    to 224x224 immediately on read so even long HD/4K uploads stay within low RAM.
    """
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {vpath}")
    try:
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if raw_fps <= 0 or not np.isfinite(raw_fps):
            raw_fps = 25.0
        est_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if est_total <= 0:
            # Fast grab-only counting pass (no BGR decode) when container omits frame count.
            cnt = 0
            while cap.grab():
                cnt += 1
            est_total = cnt
            cap.release()
            cap = cv2.VideoCapture(str(vpath))
            if not cap.isOpened():
                raise RuntimeError(f"OpenCV could not reopen video: {vpath}")

        if est_total <= 0:
            raise RuntimeError(f"No readable frames found in video: {vpath}")

        step = max(1, frame_interval)
        disp_indices = list(range(0, est_total, step))[:max_display_frames]
        if est_total <= lstm_target_frames:
            lstm_indices = list(range(est_total))
        else:
            lstm_indices = np.linspace(0, est_total - 1, lstm_target_frames, dtype=int).tolist()

        disp_needed = set(disp_indices)
        lstm_needed = set(lstm_indices)
        disp_map: Dict[int, np.ndarray] = {}
        lstm_map: Dict[int, np.ndarray] = {}
        disp_w, disp_h = 0, 0
        total_raw = 0

        idx = 0
        while True:
            if idx not in disp_needed and idx not in lstm_needed:
                if not cap.grab():
                    break
                idx += 1
                total_raw = idx
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            fh, fw = frame.shape[:2]
            if idx in disp_needed:
                if fw > max_display_width:
                    scale = max_display_width / float(fw)
                    disp_fr = cv2.resize(
                        frame,
                        (max_display_width, max(1, int(round(fh * scale)))),
                        interpolation=cv2.INTER_AREA,
                    )
                else:
                    disp_fr = frame
                if disp_w == 0 or disp_h == 0:
                    disp_h, disp_w = disp_fr.shape[:2]
                disp_map[idx] = disp_fr
            if idx in lstm_needed:
                # Preserve aspect ratio up to 480px so each model can apply its own
                # exact training resize mode ("letterbox" or legacy "squash").
                if max(fh, fw) > 480:
                    ls = 480.0 / float(max(fh, fw))
                    lstm_map[idx] = cv2.resize(
                        frame,
                        (max(1, int(round(fw * ls))), max(1, int(round(fh * ls)))),
                        interpolation=cv2.INTER_AREA,
                    )
                else:
                    lstm_map[idx] = frame
            idx += 1
            total_raw = idx

        # Handle containers whose reported frame count slightly exceeded actual decoded frames.
        display_frames = [disp_map[i] for i in disp_indices if i in disp_map]
        actual_lstm_indices = [i for i in lstm_indices if i in lstm_map]
        lstm_frames = [lstm_map[i] for i in actual_lstm_indices]

        if total_raw == 0 or not display_frames or not lstm_frames:
            raise RuntimeError(f"No readable frames decoded from video: {vpath}")
        if disp_w == 0 or disp_h == 0:
            disp_h, disp_w = display_frames[0].shape[:2]

        return display_frames, actual_lstm_indices, lstm_frames, raw_fps, total_raw, disp_w, disp_h
    finally:
        cap.release()


def _render_combined_summary_card(
    report: Dict[str, object],
    timeline_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Create a 3-panel visual summary keeping Action and Emotion results strictly separate."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.suptitle(
        f"Combined Analysis Summary — {Path(str(report['video_path'])).name}",
        fontsize=12,
        fontweight="bold",
    )

    # Panel 1: Action Recognition (UCF101 & HMDB51 kept separate).
    ax = axes[0]
    action_res = report["action_results"]  # type: ignore[assignment]
    labels, vals, colors = [], [], []
    for ds_name, color in (("ucf101", "#2f7ed8"), ("hmdb51", "#1e9e89")):
        preds = action_res.get(ds_name, [])[:3]  # type: ignore[union-attr]
        for item in preds:
            labels.append(f"[{ds_name.upper()}] {item['label']}")
            vals.append(float(item["confidence"]))
            colors.append(color)
    if labels:
        y_pos = np.arange(len(labels))[::-1]
        ax.barh(y_pos, vals, color=colors, alpha=0.9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlim(0.0, 1.0)
        for yp, v in zip(y_pos, vals):
            ax.text(min(v + 0.02, 0.88), yp, f"{v:.2f}", va="center", fontsize=8)
    ax.set_title("1. Action Predictions (Separate Models)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Confidence")
    ax.grid(axis="x", alpha=0.3)

    # Panel 2: Apparent-Emotion Cues (EMOTIC, aggregated across person-detected frames).
    ax = axes[1]
    emo_res = report["emotion_results"]  # type: ignore[assignment]
    top_e = emo_res.get("top_apparent_categories", []) if emo_res.get("enabled") else []  # type: ignore[union-attr]
    if top_e:
        e_names = [it["category"] for it in top_e][::-1]
        e_vals = [float(it["mean_confidence"]) for it in top_e][::-1]
        ax.barh(e_names, e_vals, color="#e07a2f", alpha=0.9)
        ax.set_xlim(0.0, 1.0)
        for idx, v in enumerate(e_vals):
            ax.text(min(v + 0.02, 0.88), idx, f"{v:.2f}", va="center", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No EMOTIC predictions\n(disabled or no person detected)", ha="center", va="center")
    ax.set_title("2. Apparent-Emotion Cues (EMOTIC)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Mean Confidence")
    ax.grid(axis="x", alpha=0.3)

    # Panel 3: Body Movement Timeline & Mean VAD inset note.
    ax = axes[2]
    if not timeline_df.empty:
        t = timeline_df["frame_index"].to_numpy()
        ax.plot(t, timeline_df["body_speed_mean"], label="Body Speed (norm/s)", linewidth=1.6)
        ax.plot(t, timeline_df["temp_speed_roll_mean"], label="Rolling Speed", linewidth=1.8)
        ax.set_xlabel("Sampled Frame")
        ax.set_ylabel("Speed (norm/s)")
        ax.legend(fontsize=8)
    post = report["posture_summary"]  # type: ignore[assignment]
    vad_note = ""
    if emo_res.get("enabled") and emo_res.get("mean_vad"):  # type: ignore[union-attr]
        mv = emo_res["mean_vad"]  # type: ignore[index]
        vad_note = f"\nVAD (1–10): V={mv['valence']:.2f}, A={mv['arousal']:.2f}, D={mv['dominance']:.2f}"
    ax.set_title(
        f"3. Movement ({post['posture_label']}, {post['mean_torso_inclination_deg']:.1f}°){vad_note}",
        fontsize=9.5,
        fontweight="bold",
    )
    ax.grid(alpha=0.3)

    wrapped_disclaimer = (
        "DISCLAIMER: Action labels and apparent-emotion cues are inferred strictly from observable visual/pose/context signals.\n"
        "This system does NOT infer personality, honesty/deception, actual internal emotional states, or psychological/medical conditions."
    )
    fig.text(0.5, 0.014, wrapped_disclaimer, ha="center", va="bottom", fontsize=7.5, style="italic", color="#444444")
    fig.tight_layout(rect=[0, 0.065, 1, 0.92])
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def _write_markdown_report(report: Dict[str, object], md_path: Path) -> Path:
    post = report["posture_summary"]  # type: ignore[assignment]
    action_res = report["action_results"]  # type: ignore[assignment]
    emo_res = report["emotion_results"]  # type: ignore[assignment]

    lines = [
        f"# Combined Analysis Report — `{Path(str(report['video_path'])).name}`",
        "",
        f"> **Ethical Notice:** {INTEGRATION_DISCLAIMER}",
        "",
        "## Video & Processing Summary",
        f"- **Source video:** `{report['video_path']}`",
        f"- **Raw frames / FPS:** {report['raw_frames']} frames @ {report['raw_fps']} fps",
        f"- **Pose-analyzed frames:** {report['analyzed_frames']} display frames | {report['lstm_sampled_frames']} uniform LSTM frames (aligned with training)",
        f"- **Pose detection rate:** {float(report['pose_detection_rate']) * 100:.1f}%",
        f"- **Compute device:** `{report['device']['selected']}` (AMP={report['device']['use_amp']}) | Runtime: `{report['runtime_sec']}s`",
        "",
        "## Body Posture & Movement Summary",
        f"- **Posture:** {post['posture_label']} (mean torso inclination: `{post['mean_torso_inclination_deg']}°`)",
        f"- **Movement level:** {post['movement_level']} (mean speed: `{post['mean_body_speed']}` norm/s)",
        f"- **Mean wrist–wrist distance:** `{post['mean_wrist_wrist_dist']}` (torso-normalized)",
        f"- **Hand-to-face proximity ratio:** `{float(post['hand_to_face_ratio']) * 100:.1f}%`",
        "",
        "## Action Recognition Results *(kept separate from emotion)*",
        "",
    ]

    for ds_name in ("ucf101", "hmdb51"):
        preds = action_res.get(ds_name, [])  # type: ignore[union-attr]
        lines.append(f"### {ds_name.upper()} LSTM")
        if preds:
            lines.append("| Rank | Action Label | Confidence |")
            lines.append("|---:|---|---:|")
            for rank, item in enumerate(preds, start=1):
                lines.append(f"| {rank} | `{item['label']}` | **{item['confidence']:.4f}** |")
        else:
            lines.append("_Model unavailable._")
        lines.append("")

    lines.append("## Apparent-Emotion Results (EMOTIC) *(kept separate from action)*")
    lines.append("")
    if emo_res.get("enabled") and emo_res.get("sampled_frames", 0) > 0:  # type: ignore[union-attr]
        mv = emo_res["mean_vad"]  # type: ignore[index]
        sv = emo_res["std_vad"]  # type: ignore[index]
        lines.append(
            f"- **Frames analyzed with person detected:** {emo_res['person_detected_frames']} / {emo_res['sampled_frames']}"  # type: ignore[index]
        )
        lines.append(
            f"- **Aggregated VAD (1–10 scale):** Valence = `{mv['valence']:.2f} ± {sv['valence']:.2f}` | "
            f"Arousal = `{mv['arousal']:.2f} ± {sv['arousal']:.2f}` | "
            f"Dominance = `{mv['dominance']:.2f} ± {sv['dominance']:.2f}`"
        )
        lines.append("")
        lines.append("| Rank | Apparent-Emotion Category | Mean Confidence | Std | Max |")
        lines.append("|---:|---|---:|---:|---:|")
        for rank, item in enumerate(emo_res["top_apparent_categories"], start=1):  # type: ignore[index]
            lines.append(
                f"| {rank} | `{item['category']}` | **{item['mean_confidence']:.4f}** | "
                f"{item['std_confidence']:.4f} | {item['max_confidence']:.4f} |"
            )
    else:
        lines.append("_EMOTIC apparent-emotion prediction disabled or no person detected._")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


def analyze_video(
    video_path: str | Path,
    out_dir: str | Path = PROJECT_ROOT / "results" / "integrated",
    frame_interval: int = 3,
    max_frames: int = 48,
    lstm_target_frames: int = 24,
    emotion_every: int = 6,
    enable_emotic: bool = True,
    render_video: bool = True,
    show_landmarks: bool = True,
    requested_device: str = "auto",
) -> Dict[str, object]:
    """Run full Phase 9 integrated video analysis (read-only on input video)."""
    t_start = time.perf_counter()
    vpath = Path(video_path)
    if not vpath.is_file():
        raise FileNotFoundError(f"Video file not found: {vpath}")

    device, dev_info = ar.select_device(min_free_vram_gb=0.6, requested=requested_device)
    out_video_dir = Path(out_dir) / vpath.stem
    out_video_dir.mkdir(parents=True, exist_ok=True)

    # 1. Decode display frames & training-aligned uniform LSTM frames in one pass.
    display_frames, _, lstm_frames, raw_fps, total_raw, orig_w, orig_h = _decode_video_uniform_and_display(
        vpath,
        lstm_target_frames=lstm_target_frames,
        frame_interval=frame_interval,
        max_display_frames=max_frames,
    )

    # 2. Load LSTM checkpoints first so each model runs with its exact training resize mode.
    pose_model_path = PROJECT_ROOT / "models" / "mediapipe" / "pose_landmarker_full.task"
    disp_poses: List[pd_mod.PoseFrameResult] = []
    disp_poses_secondary: List[pd_mod.PoseFrameResult] = []
    lstm_df_by_key: Dict[Tuple[str, bool], pd.DataFrame] = {}

    lstm_bundles: Dict[str, Dict[str, object]] = {}
    needed_keys: List[Tuple[str, bool]] = []
    for ds_name in ("ucf101", "hmdb51"):
        b = _load_lstm_checkpoint(PROJECT_ROOT / "models" / f"action_lstm_{ds_name}.pt", device)
        if b is not None:
            lstm_bundles[ds_name] = b
            key = (str(b.get("preprocess_mode", "squash")), bool(b.get("with_interactions", False)))
            if key not in needed_keys:
                needed_keys.append(key)

    # MediaPipe Multi-Person Pose Landmarker (CPU, num_poses=2):
    #   - Display/posture uses letterboxed square frames so joint, torso, and two-person
    #     interaction angles stay geometrically accurate on portrait/widescreen videos;
    #     overlay/bbox coordinates are un-padded back to the original aspect ratio.
    #   - Preserves distinct Person 0 and Person 1 tracks across frames without mixing.
    #   - Each LSTM runs with its exact training resize mode & interaction-feature schema.
    disp_multi_sq: List[List[pd_mod.PoseFrameResult]] = []
    disp_dt = max(1e-3, max(1, frame_interval) / raw_fps)
    lstm_dt = max(1e-3, (total_raw / max(len(lstm_frames), 1)) / raw_fps)
    with pd_mod.PoseDetector(
        model_path=pose_model_path,
        num_poses=2,
        min_pose_detection_confidence=0.4,
        min_pose_presence_confidence=0.4,
        min_tracking_confidence=0.4,
        auto_download=False,
    ) as detector:
        for i, fr in enumerate(display_frames):
            multi_sq = detector.detect_image_multi(pd_mod.letterbox_to_square(fr, 224), i, f"d{i:04d}")
            disp_multi_sq.append(multi_sq)
            if multi_sq:
                disp_poses.append(_unletterbox_pose_result(multi_sq[0], orig_w, orig_h, size=224))
                if len(multi_sq) >= 2:
                    disp_poses_secondary.append(_unletterbox_pose_result(multi_sq[1], orig_w, orig_h, size=224))
                else:
                    disp_poses_secondary.append(
                        pd_mod.PoseFrameResult(i, f"d{i:04d}", "", False, np.zeros((33, 5), np.float32), np.zeros((33, 5), np.float32))
                    )
            else:
                empty_arr = np.zeros((33, 5), np.float32)
                disp_poses.append(pd_mod.PoseFrameResult(i, f"d{i:04d}", "", False, empty_arr, empty_arr.copy()))
                disp_poses_secondary.append(pd_mod.PoseFrameResult(i, f"d{i:04d}", "", False, empty_arr.copy(), empty_arr.copy()))

        for mode, with_inter in needed_keys:
            if with_inter:
                m_multi: List[List[pd_mod.PoseFrameResult]] = []
                for i, fr in enumerate(lstm_frames):
                    pre = (
                        pd_mod.letterbox_to_square(fr, 224)
                        if mode == "letterbox"
                        else cv2.resize(fr, (224, 224), interpolation=cv2.INTER_AREA)
                    )
                    m_multi.append(detector.detect_image_multi(pre, i, f"l{i:04d}"))
                la, ma, lb, mb, _ = pd_mod.track_two_person_sequences(m_multi)
                if int(mb.sum()) > int(ma.sum()):
                    prim_l, prim_m = lb, mb
                else:
                    prim_l, prim_m = la, ma
                m_feat = fe.extract_features_from_sequence(
                    prim_l,
                    prim_m,
                    dt_sec=lstm_dt,
                    min_visibility=0.3,
                    rolling_window=ife.DEFAULT_ROLLING_WINDOW,
                )
                m_inter = ife.extract_interaction_features(
                    la,
                    ma,
                    lb,
                    mb,
                    dt_sec=lstm_dt,
                    min_visibility=ife.DEFAULT_INTERACTION_MIN_VIS,
                    rolling_window=ife.DEFAULT_ROLLING_WINDOW,
                )
                lstm_df_by_key[(mode, True)] = ife.merge_pose_and_interaction_features(
                    m_feat["frame_df"], m_inter  # type: ignore[arg-type]
                )
            else:
                m_poses: List[pd_mod.PoseFrameResult] = []
                for i, fr in enumerate(lstm_frames):
                    pre = (
                        pd_mod.letterbox_to_square(fr, 224)
                        if mode == "letterbox"
                        else cv2.resize(fr, (224, 224), interpolation=cv2.INTER_AREA)
                    )
                    m_poses.append(detector.detect_image(pre, i, f"l{i:04d}"))
                m_lms = np.stack([r.landmarks for r in m_poses], axis=0)
                m_mask = np.array([r.detected for r in m_poses], dtype=np.bool_)
                m_feat = fe.extract_features_from_sequence(m_lms, m_mask, dt_sec=lstm_dt, min_visibility=0.3)
                lstm_df_by_key[(mode, False)] = m_feat["frame_df"]  # type: ignore[assignment]

    # 3. Display timeline, tracked multi-person posture & two-person interaction features.
    d_lms_a, d_mask_a, d_lms_b, d_mask_b, max_persons_det = pd_mod.track_two_person_sequences(disp_multi_sq)
    if int(d_mask_b.sum()) > int(d_mask_a.sum()):
        disp_lms, disp_mask = d_lms_b, d_mask_b
    else:
        disp_lms, disp_mask = d_lms_a, d_mask_a
    disp_feat = fe.extract_features_from_sequence(disp_lms, disp_mask, dt_sec=disp_dt, min_visibility=0.3)
    timeline_df_full: pd.DataFrame = disp_feat["frame_df"]  # type: ignore[assignment]
    det_rate = float(disp_feat["detection_rate"])
    posture_summary = _summarize_posture_cues(timeline_df_full, det_rate)

    inter_df = ife.extract_interaction_features(
        d_lms_a,
        d_mask_a,
        d_lms_b,
        d_mask_b,
        dt_sec=disp_dt,
        min_visibility=ife.DEFAULT_INTERACTION_MIN_VIS,
        rolling_window=ife.DEFAULT_ROLLING_WINDOW,
    )
    interaction_summary = ife.summarize_interaction_features(inter_df, dt_sec=disp_dt, max_persons_detected=max_persons_det)
    two_person_ratio = float(interaction_summary["two_person_ratio"])
    close_contact_ratio = float(interaction_summary["close_contact_ratio"])

    # 4. Separate Action Recognition results + honest OOD/uncertainty diagnostics.
    action_results: Dict[str, List[Dict[str, object]]] = {}
    action_uncertainty: Dict[str, Dict[str, object]] = {}
    supported_classes: Dict[str, List[str]] = {}
    for ds_name, bundle in lstm_bundles.items():
        key = (str(bundle.get("preprocess_mode", "squash")), bool(bundle.get("with_interactions", False)))
        cls_list = list(bundle["classes"])  # type: ignore[arg-type]
        supported_classes[ds_name] = cls_list
        model_df = lstm_df_by_key[key]
        preds, probs, s_logits = _predict_lstm_action_with_diagnostics(
            bundle,
            model_df,
            device,
            top_k=5,
            dataset_name=ds_name,
            max_persons_detected=max_persons_det,
        )
        # Use the actual LSTM sampled-frame detection rate (not display frames) for uncertainty.
        if not model_df.empty and "is_detected" in model_df.columns:
            model_det_rate = float(model_df["is_detected"].to_numpy(dtype=np.float32).mean())
        else:
            model_det_rate = det_rate
        raw_val_e95 = bundle.get("val_energy_p95")
        action_results[ds_name] = preds
        action_uncertainty[ds_name] = _evaluate_action_uncertainty(
            probs=probs,
            scaled_logits=s_logits,
            dataset_name=ds_name,
            pose_detection_rate=model_det_rate,
            two_person_ratio=two_person_ratio,
            close_contact_ratio=close_contact_ratio,
            has_hug_class=any(c.lower() == "hug" for c in cls_list),
            val_energy_p95=float(raw_val_e95) if raw_val_e95 is not None else None,
        )
    lstm_bundles.clear()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 5. Apparent-Emotion Recognition (EMOTIC) using person bbox crops.
    emotion_results: Dict[str, object] = {
        "enabled": False,
        "sampled_frames": 0,
        "person_detected_frames": 0,
        "top_apparent_categories": [],
        "mean_vad": None,
        "std_vad": None,
        "disclaimer": INTEGRATION_DISCLAIMER,
    }
    emotic_by_frame: Dict[int, Dict[str, object]] = {}
    emo_timeline_rows: List[Dict[str, object]] = []

    if enable_emotic and (PROJECT_ROOT / "models" / "emotic_dual_branch.pt").is_file():
        predictor = er.EMOTICPredictor(requested_device=device.type)
        score_accum: Dict[str, List[float]] = {}
        vad_accum: List[List[float]] = []
        sampled_indices = list(range(0, len(display_frames), max(1, emotion_every)))
        person_det_frames = 0

        for f_i in sampled_indices:
            bbox = _derive_bbox_from_landmarks(disp_poses[f_i], orig_w, orig_h)
            if bbox is None:
                emo_timeline_rows.append({
                    "frame_index": f_i,
                    "person_detected": False,
                    "bbox": "",
                    "top_category": "",
                    "top_confidence": 0.0,
                    "valence": np.nan,
                    "arousal": np.nan,
                    "dominance": np.nan,
                })
                continue

            person_det_frames += 1
            pred = predictor.predict_bgr(display_frames[f_i], bbox_xyxy=bbox, top_k=6)
            emotic_by_frame[f_i] = pred
            all_s: Dict[str, float] = pred["all_category_scores"]  # type: ignore[assignment]
            for k, v in all_s.items():
                score_accum.setdefault(k, []).append(v)
            vad = pred["vad"]  # type: ignore[assignment]
            vad_accum.append([float(vad["valence"]), float(vad["arousal"]), float(vad["dominance"])])
            top0 = pred["top_categories"][0]  # type: ignore[index]
            emo_timeline_rows.append({
                "frame_index": f_i,
                "person_detected": True,
                "bbox": str(bbox),
                "top_category": top0["category"],
                "top_confidence": top0["confidence"],
                "valence": vad["valence"],
                "arousal": vad["arousal"],
                "dominance": vad["dominance"],
            })

        del predictor
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if score_accum and vad_accum:
            aggregated = sorted(
                (
                    {
                        "category": cat,
                        "mean_confidence": round(float(np.mean(vals)), 4),
                        "std_confidence": round(float(np.std(vals)), 4),
                        "max_confidence": round(float(np.max(vals)), 4),
                    }
                    for cat, vals in score_accum.items()
                ),
                key=lambda item: item["mean_confidence"],
                reverse=True,
            )
            vad_arr = np.array(vad_accum, dtype=np.float32)
            mean_v = vad_arr.mean(axis=0)
            std_v = vad_arr.std(axis=0)
            emotion_results = {
                "enabled": True,
                "sampled_frames": len(sampled_indices),
                "person_detected_frames": person_det_frames,
                "top_apparent_categories": aggregated[:8],
                "mean_vad": {
                    "valence": round(float(mean_v[0]), 3),
                    "arousal": round(float(mean_v[1]), 3),
                    "dominance": round(float(mean_v[2]), 3),
                },
                "std_vad": {
                    "valence": round(float(std_v[0]), 3),
                    "arousal": round(float(std_v[1]), 3),
                    "dominance": round(float(std_v[2]), 3),
                },
                "disclaimer": INTEGRATION_DISCLAIMER,
            }
        else:
            emotion_results["enabled"] = True
            emotion_results["sampled_frames"] = len(sampled_indices)

    # 6. Save timelines (pose/movement + emotion).
    tl_cols = [
        "frame_index", "is_detected", "torso_inclination_deg",
        "l_elbow_angle_deg", "r_elbow_angle_deg", "l_hip_angle_deg",
        "r_hip_angle_deg", "dist_wrist_wrist", "body_speed_mean", "temp_speed_roll_mean",
    ]
    timeline_df = timeline_df_full[[c for c in tl_cols if c in timeline_df_full.columns]].copy()
    timeline_csv = out_video_dir / "timeline.csv"
    timeline_df.to_csv(timeline_csv, index=False)

    inter_timeline_csv = out_video_dir / "interaction_timeline.csv"
    inter_df.to_csv(inter_timeline_csv, index=False)

    emo_timeline_csv = out_video_dir / "emotion_timeline.csv"
    pd.DataFrame(emo_timeline_rows).to_csv(emo_timeline_csv, index=False)

    # 7. Render annotated output video.
    annotated_mp4: Optional[Path] = None
    if render_video:
        annotated_mp4 = out_video_dir / f"{vpath.stem}_analyzed.mp4"
        out_w = max(orig_w, 640)
        out_h = int(round(orig_h * (out_w / orig_w)))
        out_fps = max(1.0, raw_fps / max(1, frame_interval))
        writer = cv2.VideoWriter(str(annotated_mp4), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (out_w, out_h))

        top_ucf = action_results.get("ucf101", [])
        top_hmdb = action_results.get("hmdb51", [])
        ucf_txt = f"ACTION [UCF101]: {top_ucf[0]['label']} ({top_ucf[0]['confidence']:.2f})" if top_ucf else ""
        hmdb_txt = f"ACTION [HMDB51]: {top_hmdb[0]['label']} ({top_hmdb[0]['confidence']:.2f})" if top_hmdb else ""
        last_emotic = None

        for f_i, frame in enumerate(display_frames):
            if f_i in emotic_by_frame:
                last_emotic = emotic_by_frame[f_i]
            canvas = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            if show_landmarks:
                canvas = pd_mod.draw_landmarks_on_image(canvas, disp_poses[f_i], visibility_threshold=0.3)
                if f_i < len(disp_poses_secondary) and disp_poses_secondary[f_i].detected:
                    canvas = pd_mod.draw_landmarks_on_image(canvas, disp_poses_secondary[f_i], visibility_threshold=0.3)

            if last_emotic is not None:
                sx, sy = out_w / orig_w, out_h / orig_h
                bx1, by1, bx2, by2 = last_emotic["bbox_xyxy"]  # type: ignore[misc]
                cv2.rectangle(canvas, (int(bx1 * sx), int(by1 * sy)), (int(bx2 * sx), int(by2 * sy)), (255, 200, 70), 2)

            overlay = canvas.copy()
            cv2.rectangle(overlay, (0, 0), (out_w, 68), (15, 18, 22), -1)
            canvas = cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0)
            y_cur = 18
            if ucf_txt:
                cv2.putText(canvas, ucf_txt, (10, y_cur), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 255, 150), 1, cv2.LINE_AA)
                y_cur += 19
            if hmdb_txt:
                cv2.putText(canvas, hmdb_txt, (10, y_cur), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 220, 255), 1, cv2.LINE_AA)
                y_cur += 19
            if last_emotic is not None:
                te = last_emotic["top_categories"][:2]  # type: ignore[index]
                vd = last_emotic["vad"]  # type: ignore[assignment]
                e_str = "EMOTION [apparent]: " + ", ".join(f"{c['category']}({c['confidence']:.2f})" for c in te)
                e_str += f" | V={vd['valence']:.1f} A={vd['arousal']:.1f} D={vd['dominance']:.1f}"
                cv2.putText(canvas, e_str, (10, y_cur), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 220, 140), 1, cv2.LINE_AA)

            cv2.rectangle(canvas, (0, out_h - 20), (out_w, out_h), (15, 18, 22), -1)
            cv2.putText(
                canvas,
                "Apparent cues only - NOT personality, honesty, or internal emotional state.",
                (10, out_h - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (215, 215, 215),
                1,
                cv2.LINE_AA,
            )
            writer.write(canvas)
        writer.release()

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    report: Dict[str, object] = {
        "video_path": str(vpath),
        "device": dev_info,
        "runtime_sec": elapsed_sec,
        "raw_frames": total_raw,
        "raw_fps": round(raw_fps, 2),
        "analyzed_frames": len(display_frames),
        "lstm_sampled_frames": len(lstm_frames),
        "frame_interval": frame_interval,
        "pose_detection_rate": round(det_rate, 4),
        "posture_summary": posture_summary,
        "interaction_summary": interaction_summary,
        # Strictly separated action and emotion sections:
        "action_results": action_results,
        "action_uncertainty": action_uncertainty,
        "supported_classes": supported_classes,
        "emotion_results": emotion_results,
        "outputs": {
            "timeline_csv": str(timeline_csv),
            "interaction_timeline_csv": str(inter_timeline_csv),
            "emotion_timeline_csv": str(emo_timeline_csv),
            "annotated_video": str(annotated_mp4) if annotated_mp4 else None,
        },
        "disclaimer": INTEGRATION_DISCLAIMER,
    }

    summary_png = _render_combined_summary_card(report, timeline_df, out_video_dir / "combined_summary.png")
    report_md = _write_markdown_report(report, out_video_dir / "combined_report.md")
    report_json = out_video_dir / "combined_report.json"
    report["outputs"]["combined_summary_png"] = str(summary_png)  # type: ignore[index]
    report["outputs"]["report_md"] = str(report_md)  # type: ignore[index]
    report["outputs"]["report_json"] = str(report_json)  # type: ignore[index]
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    LOGGER.info("Phase 9 combined analysis complete for %s in %.2fs -> %s", vpath.name, elapsed_sec, report_json)
    return report
