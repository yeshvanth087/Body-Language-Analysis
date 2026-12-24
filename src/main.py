"""Phase 11: Unified command-line inference pipeline for Body Language Analysis from Video.

Strictly inference-only: NEVER retrains models, modifies original datasets, or
overwrites existing trained weights.

Supports:
    .venv\\Scripts\\python.exe src\\main.py --video sample.mp4
    .venv\\Scripts\\python.exe src\\main.py --video sample.mp4 --output-dir results\\cli_runs --device auto --show-landmarks
    .venv\\Scripts\\python.exe src\\main.py --video sample.mp4 --device cpu --no-emotion
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import body_language_pipeline as blp  # noqa: E402

LOGGER = logging.getLogger("main_cli")

REQUIRED_MODELS: Dict[str, Tuple[str, str]] = {
    "mediapipe_pose": (
        "models/mediapipe/pose_landmarker_full.task",
        "Run `src/pose_detection.py` once to download the MediaPipe pose model.",
    ),
    "ucf101_lstm": (
        "models/action_lstm_ucf101.pt",
        "Run `src/action_recognition.py --dataset ucf101` to train & save weights.",
    ),
    "hmdb51_lstm": (
        "models/action_lstm_hmdb51.pt",
        "Run `src/action_recognition.py --dataset hmdb51` to train & save weights.",
    ),
    "emotic_dual_branch": (
        "models/emotic_dual_branch.pt",
        "Run `src/emotic_emotion.py` to train & save EMOTIC weights.",
    ),
}


def setup_logging(log_file: Optional[Path] = None, level: int = logging.INFO) -> None:
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    if root_logger.handlers:
        return
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(fmt)
    root_logger.addHandler(console)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(fmt)
        root_logger.addHandler(fh)


def check_required_weights(
    project_root: Path = PROJECT_ROOT,
    require_emotic: bool = True,
) -> List[str]:
    """Validate that required pretrained model weights exist on disk.

    Returns a list of human-readable error strings (empty list means all ready).
    """
    missing: List[str] = []
    for name, (rel_path, hint) in REQUIRED_MODELS.items():
        if name == "emotic_dual_branch" and not require_emotic:
            continue
        full_path = project_root / rel_path
        if not full_path.is_file() or full_path.stat().st_size == 0:
            missing.append(f"Missing '{name}' weights at: {full_path} | Fix: {hint}")
    return missing


def log_device_preflight(requested_device: str) -> None:
    """Log CUDA / free VRAM status before inference (never allocates heavy tensors)."""
    if requested_device == "cpu":
        LOGGER.info("Device requested: CPU (fallback mode).")
        return
    if torch.cuda.is_available():
        try:
            free_b, total_b = torch.cuda.mem_get_info(0)
            free_gb = free_b / (1024 ** 3)
            total_gb = total_b / (1024 ** 3)
            LOGGER.info(
                "CUDA detected: %s | Free VRAM: %.2f GB / %.2f GB | AMP FP16 enabled (memory-safe sequential loading).",
                torch.cuda.get_device_name(0),
                free_gb,
                total_gb,
            )
        except RuntimeError as exc:
            LOGGER.warning("CUDA query failed (%s); pipeline will fall back safely to CPU.", exc)
    else:
        LOGGER.warning("CUDA is not available; falling back automatically to CPU.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Unified CLI inference pipeline for Body Language Analysis from Video. "
            "Runs pose detection, body movement analysis, separate action LSTM models, "
            "and EMOTIC apparent-emotion prediction (inference only; never retrains)."
        ),
    )
    parser.add_argument(
        "--video",
        required=True,
        help="Path to input video file (e.g., sample.mp4, .avi, .mov, .mkv).",
    )
    parser.add_argument(
        "--output-dir",
        default="results/cli_runs",
        help="Directory where JSON/Markdown reports, CSVs, and annotated MP4 are saved.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Compute device selection (auto prefers CUDA if free VRAM is sufficient, else CPU).",
    )
    parser.add_argument(
        "--show-landmarks",
        action="store_true",
        help="Overlay detected 33-joint body pose landmarks onto the annotated output video.",
    )
    parser.add_argument("--frame-interval", type=int, default=3, help="Sample 1 display frame every N frames.")
    parser.add_argument("--max-frames", type=int, default=48, help="Maximum display frames to analyze.")
    parser.add_argument("--emotion-every", type=int, default=6, help="Run EMOTIC every N sampled display frames.")
    parser.add_argument("--no-emotion", action="store_true", help="Skip EMOTIC apparent-emotion model.")
    parser.add_argument("--no-render", action="store_true", help="Skip writing annotated MP4 video.")
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    setup_logging(log_file=out_dir / "cli_inference.log", level=getattr(logging, args.log_level))

    video_path = Path(args.video)
    if not video_path.is_file():
        LOGGER.error("Input video file not found: %s", video_path)
        return 2

    missing_weights = check_required_weights(PROJECT_ROOT, require_emotic=not args.no_emotion)
    if missing_weights:
        LOGGER.error("Cannot run inference — required model weights are missing:")
        for msg in missing_weights:
            LOGGER.error("  - %s", msg)
        return 3

    log_device_preflight(args.device)

    try:
        report = blp.analyze_video(
            video_path=video_path,
            out_dir=out_dir,
            frame_interval=args.frame_interval,
            max_frames=args.max_frames,
            lstm_target_frames=24,
            emotion_every=args.emotion_every,
            enable_emotic=not args.no_emotion,
            render_video=not args.no_render,
            show_landmarks=args.show_landmarks,
            requested_device=args.device,
        )
    except torch.cuda.OutOfMemoryError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        LOGGER.error(
            "CUDA out of memory on RTX 3050 (4 GB VRAM). "
            "Retry with `--device cpu`, lower `--max-frames`, or increase `--emotion-every`."
        )
        return 4
    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("Inference pipeline failed: %s", exc)
        return 1

    # Print clean summary + exact output artifact locations.
    print("\n=== BODY LANGUAGE ANALYSIS SUMMARY ===")
    print(f"Video:             {report['video_path']}")
    print(f"Device:            {report['device']['selected']} (AMP={report['device']['use_amp']})")
    print(f"Runtime:           {report['runtime_sec']}s")
    print(f"Pose detection:    {float(report['pose_detection_rate']) * 100:.1f}%")
    post = report["posture_summary"]
    print(f"Posture / speed:   {post['posture_label']} ({post['mean_torso_inclination_deg']} deg) | {post['movement_level']} ({post['mean_body_speed']} norm/s)")

    print("\n--- Action Recognition Results (separate from emotion) ---")
    for ds_name, preds in report["action_results"].items():
        if preds:
            top_str = ", ".join(f"{p['label']} ({p['confidence']:.2f})" for p in preds[:3])
            print(f"  {ds_name.upper()}: {top_str}")

    emo = report["emotion_results"]
    print("\n--- Apparent-Emotion Results (EMOTIC, separate from action) ---")
    if emo.get("enabled") and emo.get("top_apparent_categories"):
        e_str = ", ".join(
            f"{e['category']} ({e['mean_confidence']:.2f})"
            for e in emo["top_apparent_categories"][:5]
        )
        mv = emo["mean_vad"]
        print(f"  Top cues: {e_str}")
        print(f"  Mean VAD (1-10): V={mv['valence']:.2f}, A={mv['arousal']:.2f}, D={mv['dominance']:.2f}")
    else:
        print("  Disabled or no person detected.")

    print("\n--- Saved Outputs ---")
    for k, v in report["outputs"].items():
        if v:
            print(f"  {k}: {v}")
    print(f"\n{report['disclaimer']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
