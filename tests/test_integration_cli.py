"""Integration & CLI tests for Phase 9 (Model Integration) & CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import body_language_pipeline as blp  # noqa: E402


def test_cli_check_env() -> None:
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "src" / "cli.py"), "check-env"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["models_ready"]["mediapipe_pose"] is True
    assert data["models_ready"]["ucf101_lstm"] is True
    assert data["models_ready"]["hmdb51_lstm"] is True
    assert data["models_ready"]["emotic_dual_branch"] is True


def test_phase9_separate_results_and_combined_report(tmp_path: Path) -> None:
    sample_vid = next(
        (PROJECT_ROOT / "datasets" / "UCF101" / "UCF-101" / "BodyWeightSquats").glob("*.avi")
    )
    report = blp.analyze_video(
        video_path=sample_vid,
        out_dir=tmp_path,
        frame_interval=5,
        max_frames=20,
        lstm_target_frames=24,
        emotion_every=6,
        enable_emotic=True,
        render_video=True,
        requested_device="auto",
    )
    # Action and emotion blocks must remain strictly separate.
    assert "action_results" in report and "emotion_results" in report
    assert "ucf101" in report["action_results"]
    assert "hmdb51" in report["action_results"]
    assert "confidence" in report["action_results"]["ucf101"][0]
    assert report["emotion_results"]["enabled"] is True
    assert report["emotion_results"]["person_detected_frames"] > 0
    assert "mean_confidence" in report["emotion_results"]["top_apparent_categories"][0]

    # Ethical boundary explicitly documented.
    disc = str(report["disclaimer"]).lower()
    assert "personality" in disc and "honesty" in disc and "psychological" in disc

    # Combined outputs all generated and valid.
    for key in ("timeline_csv", "emotion_timeline_csv", "annotated_video", "combined_summary_png", "report_md", "report_json"):
        p = Path(report["outputs"][key])
        assert p.is_file(), f"Missing output '{key}': {p}"

    img = cv2.imread(str(report["outputs"]["combined_summary_png"]))
    assert img is not None and img.size > 0


def test_missing_video_raises_cleanly() -> None:
    with pytest.raises(FileNotFoundError):
        blp.analyze_video(PROJECT_ROOT / "does_not_exist.mp4")
