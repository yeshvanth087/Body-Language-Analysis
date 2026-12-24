"""Phase 11: Command-line interface for Body Language Analysis from Video.

Examples:
    .venv\\Scripts\\python.exe src\\cli.py check-env
    .venv\\Scripts\\python.exe src\\cli.py analyze-video --video path\\to\\video.avi
    .venv\\Scripts\\python.exe src\\cli.py analyze-image --image path\\to\\image.jpg --bbox 10 20 200 300
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import body_language_pipeline as blp  # noqa: E402
from src import emotion_recognition as er  # noqa: E402


def _cmd_check_env() -> int:
    cuda = torch.cuda.is_available()
    gpu = torch.cuda.get_device_name(0) if cuda else None
    free_gb, total_gb = (0.0, 0.0)
    if cuda:
        try:
            fb, tb = torch.cuda.mem_get_info(0)
            free_gb, total_gb = round(fb / (1024 ** 3), 2), round(tb / (1024 ** 3), 2)
        except RuntimeError:
            cuda, gpu = False, None
            free_gb, total_gb = 0.0, 0.0

    expected_models = {
        "mediapipe_pose": "models/mediapipe/pose_landmarker_full.task",
        "ucf101_lstm": "models/action_lstm_ucf101.pt",
        "hmdb51_lstm": "models/action_lstm_hmdb51.pt",
        "emotic_dual_branch": "models/emotic_dual_branch.pt",
        "ntu_skeleton_bigru": "models/ntu_skeleton_net.pt",
    }
    models_status = {k: (PROJECT_ROOT / p).is_file() for k, p in expected_models.items()}
    payload = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": cuda,
        "gpu": gpu,
        "total_vram_gb": total_gb,
        "free_vram_gb": free_gb,
        "models_ready": models_status,
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_analyze_video(args: argparse.Namespace) -> int:
    report = blp.analyze_video(
        video_path=args.video,
        out_dir=args.out_dir,
        frame_interval=args.frame_interval,
        max_frames=args.max_frames,
        emotion_every=args.emotion_every,
        enable_emotic=not args.no_emotion,
        render_video=not args.no_render,
        requested_device=args.device,
    )
    print(json.dumps(report, indent=2))
    return 0


def _cmd_analyze_image(args: argparse.Namespace) -> int:
    predictor = er.EMOTICPredictor(requested_device=args.device)
    res = predictor.predict_image_file(args.image, bbox_xyxy=args.bbox, top_k=args.top_k)
    print(json.dumps(res, indent=2))
    return 0


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    parser = argparse.ArgumentParser(description="Body Language Analysis from Video — CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check-env", help="Inspect Python/PyTorch/GPU status and trained model availability.")

    pv = sub.add_parser("analyze-video", help="Run full integrated video analysis.")
    pv.add_argument("--video", required=True, help="Path to input video file.")
    pv.add_argument("--out-dir", default="results/integrated")
    pv.add_argument("--frame-interval", type=int, default=3)
    pv.add_argument("--max-frames", type=int, default=48)
    pv.add_argument("--emotion-every", type=int, default=6)
    pv.add_argument("--no-emotion", action="store_true")
    pv.add_argument("--no-render", action="store_true")
    pv.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")

    pi = sub.add_parser("analyze-image", help="Run EMOTIC apparent-emotion inference on one image.")
    pi.add_argument("--image", required=True, help="Path to input image file.")
    pi.add_argument("--bbox", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"), default=None)
    pi.add_argument("--top-k", type=int, default=6)
    pi.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")

    args = parser.parse_args()
    if args.command == "check-env":
        return _cmd_check_env()
    if args.command == "analyze-video":
        return _cmd_analyze_video(args)
    if args.command == "analyze-image":
        return _cmd_analyze_image(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
