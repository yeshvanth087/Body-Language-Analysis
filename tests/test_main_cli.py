"""Phase 11 tests for unified CLI (`src/main.py`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import main as cli_main  # noqa: E402


def test_missing_video_returns_clean_error_code(tmp_path: Path) -> None:
    rc = cli_main.main([
        "--video", str(tmp_path / "nonexistent.mp4"),
        "--output-dir", str(tmp_path / "out"),
    ])
    assert rc == 2


def test_missing_weights_detected_with_clear_message(tmp_path: Path) -> None:
    missing = cli_main.check_required_weights(project_root=tmp_path, require_emotic=True)
    assert len(missing) == 4
    assert all("Missing" in m and "Fix:" in m for m in missing)


def test_cli_runs_on_two_sample_videos(tmp_path: Path) -> None:
    videos = [
        PROJECT_ROOT / "datasets" / "UCF101" / "UCF-101" / "BodyWeightSquats" / "v_BodyWeightSquats_g10_c02.avi",
        PROJECT_ROOT / "extracted_features" / "hmdb51_videos" / "clap" / "Deutscher_Klatsch_-_The_Clap_-_Lexy_clap_f_cm_np1_fr_med_5.avi",
    ]
    out_dir = tmp_path / "cli_out"
    for vid in videos:
        assert vid.is_file()
        proc = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "src" / "main.py"),
                "--video", str(vid),
                "--output-dir", str(out_dir),
                "--device", "auto",
                "--show-landmarks",
                "--frame-interval", "5",
                "--max-frames", "18",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"CLI failed on {vid.name}:\n{proc.stdout}\n{proc.stderr}"
        report_json = out_dir / vid.stem / "combined_report.json"
        assert report_json.is_file()
        data = json.loads(report_json.read_text(encoding="utf-8"))
        assert "action_results" in data and "emotion_results" in data
        assert Path(data["outputs"]["annotated_video"]).is_file()
