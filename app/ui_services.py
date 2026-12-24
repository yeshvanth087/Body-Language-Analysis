"""Thin service adapter connecting the Streamlit UI to `src/` pipelines.

Contains NO duplicated model architecture or training logic — delegates all
inference directly to `src.body_language_pipeline`, `src.ntu_recognition`, and
`src.ntu_skeleton_preprocessing`. All history and benchmark values are read
strictly from real files on disk (never fabricated).
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import body_language_pipeline as blp  # noqa: E402
from src import ntu_recognition as ntu_rec  # noqa: E402
from src import ntu_skeleton_preprocessing as ntu_pre  # noqa: E402

ALLOWED_VIDEO_EXTENSIONS: Tuple[str, ...] = (".mp4", ".avi", ".mov")
MAX_UPLOAD_MB: int = 200

EXPECTED_MODELS: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "MediaPipe Pose Landmarker",
        "models/mediapipe/pose_landmarker_full.task",
        "Pose Engine",
        "Detects 33 2D/3D body landmarks per frame with visibility and presence scores.",
    ),
    (
        "UCF101 Action LSTM",
        "models/action_lstm_ucf101.pt",
        "Action AI",
        "Recognizes body-motion classes from normalized 24-frame pose sequences (grouped split).",
    ),
    (
        "HMDB51 Action LSTM",
        "models/action_lstm_hmdb51.pt",
        "Action AI",
        "Recognizes social and gesture actions using official HMDB51 Split 1.",
    ),
    (
        "EMOTIC Dual-Branch CNN",
        "models/emotic_dual_branch.pt",
        "Emotion AI",
        "Predicts 26 apparent-emotion cues plus Valence, Arousal, and Dominance (1–10).",
    ),
    (
        "NTU RGB+D Skeleton BiGRU",
        "models/ntu_skeleton_net.pt",
        "Skeleton AI",
        "Standalone 25-joint 3D Kinect skeleton classifier trained on official Cross-Subject split.",
    ),
)

HISTORY_ROOTS: Tuple[Tuple[str, str], ...] = (
    ("Web App", "results/streamlit_runs"),
    ("CLI", "results/cli_runs"),
    ("Pipeline", "results/integrated"),
)

NTU_CACHE_PATH = PROJECT_ROOT / "extracted_features" / "ntu60" / "ntu_sub10_p100.npz"
NTU_CKPT_PATH = PROJECT_ROOT / "models" / "ntu_skeleton_net.pt"


def get_runtime_status() -> Dict[str, object]:
    """Return lightweight hardware and trained-model readiness metadata."""
    cuda_ok = torch.cuda.is_available()
    gpu_name: Optional[str] = None
    free_gb, total_gb = 0.0, 0.0
    if cuda_ok:
        try:
            gpu_name = torch.cuda.get_device_name(0)
            fb, tb = torch.cuda.mem_get_info(0)
            free_gb = round(fb / (1024 ** 3), 2)
            total_gb = round(tb / (1024 ** 3), 2)
        except RuntimeError:
            cuda_ok = False
            gpu_name = None
            free_gb, total_gb = 0.0, 0.0

    models = [
        {
            "label": label,
            "path": rel,
            "category": cat,
            "description": desc,
            "ready": (PROJECT_ROOT / rel).is_file(),
        }
        for label, rel, cat, desc in EXPECTED_MODELS
    ]
    return {
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "free_vram_gb": free_gb,
        "total_vram_gb": total_gb,
        "models": models,
        "ready_count": sum(1 for m in models if m["ready"]),
        "total_models": len(models),
        "all_inference_models_ready": all(
            m["ready"] for m in models if "NTU" not in str(m["label"])
        ),
        "ntu_ready": NTU_CKPT_PATH.is_file() and NTU_CACHE_PATH.is_file(),
    }


def load_model_benchmarks() -> Dict[str, Dict[str, object]]:
    """Read real evaluation metrics JSON files from `results/` if available."""
    mapping = {
        "ucf101": PROJECT_ROOT / "results" / "action_recognition" / "ucf101" / "metrics.json",
        "hmdb51": PROJECT_ROOT / "results" / "action_recognition" / "hmdb51" / "metrics.json",
        "emotic": PROJECT_ROOT / "results" / "emotic" / "metrics.json",
        "ntu": PROJECT_ROOT / "results" / "ntu_recognition" / "metrics.json",
    }
    out: Dict[str, Dict[str, object]] = {}
    for key, path in mapping.items():
        if path.is_file():
            try:
                out[key] = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
    return out


def scan_analysis_history() -> List[Dict[str, object]]:
    """Scan existing `combined_report.json` runs on disk (zero fabricated entries)."""
    entries: List[Dict[str, object]] = []
    for source_label, rel_root in HISTORY_ROOTS:
        root = PROJECT_ROOT / rel_root
        if not root.is_dir():
            continue
        for json_file in root.rglob("combined_report.json"):
            try:
                stat = json_file.stat()
                data = json.loads(json_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue

            video_raw = str(data.get("video_path", json_file.parent.name))
            video_name = Path(video_raw).name
            action_res = data.get("action_results", {}) or {}
            ucf_top = action_res.get("ucf101", [])
            hmdb_top = action_res.get("hmdb51", [])
            top_action = "—"
            top_conf = 0.0
            if ucf_top:
                top_action = f"{ucf_top[0]['label']} (UCF101)"
                top_conf = float(ucf_top[0].get("confidence", 0.0))
            elif hmdb_top:
                top_action = f"{hmdb_top[0]['label']} (HMDB51)"
                top_conf = float(hmdb_top[0].get("confidence", 0.0))

            hmdb_label = (
                f"{hmdb_top[0]['label']} ({float(hmdb_top[0]['confidence']) * 100:.0f}%)"
                if hmdb_top
                else "—"
            )
            emo_res = data.get("emotion_results", {}) or {}
            top_emo = "—"
            if emo_res.get("enabled") and emo_res.get("top_apparent_categories"):
                e0 = emo_res["top_apparent_categories"][0]
                top_emo = f"{e0['category']} ({float(e0['mean_confidence']) * 100:.0f}%)"

            dt_local = dt.datetime.fromtimestamp(stat.st_mtime)
            entries.append(
                {
                    "video_name": video_name,
                    "source": source_label,
                    "date": dt_local.strftime("%Y-%m-%d %H:%M"),
                    "timestamp": stat.st_mtime,
                    "predicted_action": top_action,
                    "confidence": round(top_conf, 4),
                    "hmdb_action": hmdb_label,
                    "top_apparent_emotion": top_emo,
                    "pose_rate": round(float(data.get("pose_detection_rate", 0.0)) * 100.0, 1),
                    "runtime_sec": float(data.get("runtime_sec", 0.0)),
                    "device": str((data.get("device") or {}).get("selected", "cpu")).upper(),
                    "status": "Completed",
                    "report_path": str(json_file),
                }
            )

    entries.sort(key=lambda r: float(r["timestamp"]), reverse=True)
    return entries


def load_history_report(report_json_path: str | Path) -> Optional[Dict[str, object]]:
    """Load a real saved `combined_report.json` from disk."""
    p = Path(report_json_path)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def validate_uploaded_file(filename: str, size_bytes: int, max_mb: int = MAX_UPLOAD_MB) -> Optional[str]:
    """Validate file extension and size; return error message or None if valid."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        allowed = ", ".join(e.upper().lstrip(".") for e in ALLOWED_VIDEO_EXTENSIONS)
        return f"Unsupported file format '{ext or 'unknown'}'. Please upload one of: {allowed}."
    if size_bytes <= 0:
        return "Uploaded file is empty (0 bytes). Please choose a valid video file."
    max_bytes = max_mb * 1024 * 1024
    if size_bytes > max_bytes:
        size_mb = size_bytes / (1024 ** 2)
        return (
            f"File is too large ({size_mb:.1f} MB > {max_mb} MB limit). "
            "Trim the clip or use the CLI (`src/main.py`) for very large videos."
        )
    return None


def list_sample_videos() -> List[Dict[str, str]]:
    """Return curated sample videos from the workspace if present."""
    candidates = [
        (
            "UCF101 — Fencing (sample)",
            "datasets/UCF101/UCF-101/Fencing/v_Fencing_g09_c05.avi",
        ),
        (
            "UCF101 — BodyWeightSquats (sample)",
            "datasets/UCF101/UCF-101/BodyWeightSquats/v_BodyWeightSquats_g10_c02.avi",
        ),
        (
            "HMDB51 — wave (sample)",
            "extracted_features/hmdb51_videos/wave/DONNIE_DARKO_wave_u_nm_np1_le_goo_8.avi",
        ),
        (
            "HMDB51 — clap (sample)",
            "extracted_features/hmdb51_videos/clap/Deutscher_Klatsch_-_The_Clap_-_Lexy_clap_f_cm_np1_fr_med_5.avi",
        ),
    ]
    available: List[Dict[str, str]] = []
    for label, rel in candidates:
        full = PROJECT_ROOT / rel
        if full.is_file():
            available.append({"label": label, "path": str(full)})
    return available


def save_uploaded_stream(filename: str, file_obj: object, chunk_size: int = 1024 * 1024) -> Path:
    """Stream uploaded video to disk in 1 MB chunks to avoid double-buffering RAM."""
    suffix = Path(filename).suffix.lower() or ".mp4"
    safe_name = Path(filename).name
    tmp_dir = Path(tempfile.mkdtemp(prefix="bodylang_upload_"))
    target = tmp_dir / (safe_name if safe_name.lower().endswith(suffix) else f"upload{suffix}")

    if hasattr(file_obj, "seek"):
        file_obj.seek(0)  # type: ignore[union-attr]
    with target.open("wb") as out_fh:
        if hasattr(file_obj, "read"):
            while True:
                chunk = file_obj.read(chunk_size)  # type: ignore[union-attr]
                if not chunk:
                    break
                out_fh.write(chunk)
        else:
            out_fh.write(bytes(file_obj))  # type: ignore[arg-type]
    return target


def cleanup_temp_upload(file_path: Optional[Path]) -> None:
    """Safely delete a staged temporary upload file and its `bodylang_upload_*` folder."""
    if file_path is None:
        return
    try:
        resolved = file_path.resolve()
        temp_root = Path(tempfile.gettempdir()).resolve()
        parent = resolved.parent
        # Only ever remove files created inside our own temp prefix directory.
        if parent.name.startswith("bodylang_upload_") and temp_root in parent.parents:
            shutil.rmtree(parent, ignore_errors=True)
    except OSError:
        return


def run_video_analysis(
    video_path: Path,
    frame_interval: int = 3,
    max_frames: int = 48,
    emotion_every: int = 6,
    enable_emotic: bool = True,
    render_video: bool = True,
    show_landmarks: bool = True,
    device: str = "auto",
) -> Dict[str, object]:
    """Invoke the shared Phase 9 integrated pipeline (inference only; never retrains)."""
    return blp.analyze_video(
        video_path=video_path,
        out_dir=PROJECT_ROOT / "results" / "streamlit_runs",
        frame_interval=frame_interval,
        max_frames=max_frames,
        lstm_target_frames=24,
        emotion_every=emotion_every,
        enable_emotic=enable_emotic,
        render_video=render_video,
        show_landmarks=show_landmarks,
        requested_device=device,
    )


def extract_landmark_preview_frames(
    annotated_video_path: Optional[str],
    max_frames: int = 6,
) -> List[Tuple[str, np.ndarray]]:
    """Sample evenly spaced RGB frames from the annotated output video for display."""
    if not annotated_video_path:
        return []
    path = Path(annotated_video_path)
    if not path.is_file():
        return []

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return []
    try:
        frames_rgb: List[np.ndarray] = []
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not frames_rgb:
            return []
        if len(frames_rgb) <= max_frames:
            idxs = list(range(len(frames_rgb)))
        else:
            idxs = sorted({int(round(i)) for i in np.linspace(0, len(frames_rgb) - 1, max_frames)})
        return [(f"Frame {i}", frames_rgb[i]) for i in idxs]
    finally:
        cap.release()


def read_report_downloads(report: Dict[str, object]) -> Dict[str, bytes]:
    """Read generated report artifacts into bytes for Streamlit download buttons."""
    outputs = report.get("outputs", {}) or {}
    bundle: Dict[str, bytes] = {
        "json": json.dumps(report, indent=2).encode("utf-8"),
    }
    for key, path_key in (
        ("md", "report_md"),
        ("timeline_csv", "timeline_csv"),
        ("emotion_csv", "emotion_timeline_csv"),
    ):
        p_str = outputs.get(path_key) if isinstance(outputs, dict) else None
        if p_str and Path(p_str).is_file():
            bundle[key] = Path(p_str).read_bytes()
    return bundle


# ---------------------------------------------------------------------------
# NTU RGB+D 3D SKELETON INFERENCE HELPERS (REAL MODEL + REAL CACHE)
# ---------------------------------------------------------------------------
_NTU_CACHE_MEM: Optional[Dict[str, np.ndarray]] = None


def load_ntu_cache_metadata() -> Tuple[bool, List[Dict[str, object]]]:
    """List test-split NTU skeleton sequences available in the local cache."""
    global _NTU_CACHE_MEM
    if not (NTU_CACHE_PATH.is_file() and NTU_CKPT_PATH.is_file()):
        return False, []
    if _NTU_CACHE_MEM is None:
        raw = np.load(NTU_CACHE_PATH, allow_pickle=False)
        _NTU_CACHE_MEM = {k: raw[k] for k in raw.files}

    classes = [str(c) for c in _NTU_CACHE_MEM["classes"]]
    y = _NTU_CACHE_MEM["y"]
    xsub_train = _NTU_CACHE_MEM["xsub_is_train"].astype(bool)
    subjects = _NTU_CACHE_MEM["subjects"]

    # Return up to 3 unseen-subject test sequences per action class for crisp browsing.
    per_cls_counts: Dict[int, int] = {}
    items: List[Dict[str, object]] = []
    for idx in np.where(~xsub_train)[0]:
        cls_id = int(y[idx])
        if per_cls_counts.get(cls_id, 0) >= 3:
            continue
        per_cls_counts[cls_id] = per_cls_counts.get(cls_id, 0) + 1
        cls_name = classes[cls_id]
        items.append(
            {
                "index": int(idx),
                "label": f"{cls_name} — Subject P{int(subjects[idx]):03d} (seq #{int(idx)})",
                "true_class": cls_name,
                "subject": int(subjects[idx]),
            }
        )
    return True, items


def run_ntu_skeleton_inference(seq_index: int, requested_device: str = "auto") -> Dict[str, object]:
    """Run real `NTUSkeletonBiGRU` inference on one cached NTU RGB+D test sequence."""
    global _NTU_CACHE_MEM
    if _NTU_CACHE_MEM is None:
        load_ntu_cache_metadata()
    assert _NTU_CACHE_MEM is not None

    ckpt = torch.load(str(NTU_CKPT_PATH), map_location="cpu", weights_only=False)
    classes = [str(c) for c in ckpt["classes"]]
    mean = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
    std = np.asarray(ckpt["scaler_std"], dtype=np.float32)

    device, dev_info = ntu_rec.select_device(requested=requested_device)
    model = ntu_rec.NTUSkeletonBiGRU(input_dim=int(ckpt["input_dim"]), num_classes=len(classes))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    raw_seq = _NTU_CACHE_MEM["X"][seq_index].astype(np.float32)  # (T, 150)
    norm_seq = np.clip((raw_seq - mean) / std, -8.0, 8.0)

    x_t = torch.from_numpy(norm_seq).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(x_t)
        probs = torch.softmax(logits.float(), dim=1).squeeze(0).cpu().numpy()

    ranked = sorted(
        ((classes[i], float(probs[i])) for i in range(len(classes))),
        key=lambda kv: kv[1],
        reverse=True,
    )

    # Reshape raw normalized skeleton coordinates: (T, 25, 6) -> coords (T, 25, 3) + vel (T, 25, 3).
    skel = raw_seq.reshape(raw_seq.shape[0], ntu_pre.NUM_JOINTS, 6)
    coords_3d = skel[:, :, 0:3]
    vel_3d = skel[:, :, 3:6]
    joint_speeds = np.linalg.norm(vel_3d, axis=-1)  # (T, 25)
    mean_joint_speed = joint_speeds.mean(axis=0)    # (25,)
    frame_energy = joint_speeds.mean(axis=1)        # (T,)

    true_cls = str(_NTU_CACHE_MEM["classes"][int(_NTU_CACHE_MEM["y"][seq_index])])
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "seq_index": seq_index,
        "true_class": true_cls,
        "subject": int(_NTU_CACHE_MEM["subjects"][seq_index]),
        "device": dev_info["selected"],
        "top_predictions": [{"label": lbl, "confidence": round(sc, 4)} for lbl, sc in ranked[:5]],
        "coords_3d": coords_3d,
        "joint_names": list(ntu_pre.KINECT_V2_JOINTS),
        "bones": list(ntu_pre.KINECT_V2_BONES),
        "mean_joint_speed": mean_joint_speed,
        "frame_energy": frame_energy,
        "num_frames": int(coords_3d.shape[0]),
    }
