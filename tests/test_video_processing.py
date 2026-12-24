"""Phase 3 tests for `src/video_processing.py`.

Verifies:
1. Sample frame extraction on >= 5 real UCF101 videos.
2. Sample frame extraction on >= 5 real HMDB51 videos.
3. Consistent resized resolution, preserved class labels, and organized output paths.
4. Metadata CSV contains video_path, class_label, frame_count, fps, status, etc.
5. Corrupted / zero-byte / missing videos are handled gracefully without crashing.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import video_processing as vp  # noqa: E402


@pytest.fixture(scope="module")
def config() -> dict:
    return vp.load_config(PROJECT_ROOT / "configs" / "dataset_paths.yaml")


@pytest.mark.parametrize("dataset", ["ucf101", "hmdb51"])
def test_sample_video_extraction(dataset: str, config: dict, tmp_path: Path) -> None:
    test_cfg = {
        **config,
        "outputs": {
            **config["outputs"],
            "frames_dir": str(tmp_path / "frames"),
            "manifests_dir": str(tmp_path / "manifests"),
        },
    }
    records, manifest_path = vp.process_dataset(
        dataset_name=dataset,
        config=test_cfg,
        project_root=PROJECT_ROOT,
        max_videos=5,
        frame_interval=5,
        resize_wh=(224, 224),
        max_frames=20,
    )

    assert len(records) >= 5, f"Expected at least 5 videos for {dataset}, got {len(records)}"
    assert manifest_path.is_file(), f"Manifest CSV not written: {manifest_path}"

    # Verify manifest columns and row count.
    with manifest_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(records)
    for col in ("video_path", "class_label", "frame_count", "fps", "extracted_frame_count", "status"):
        assert col in rows[0], f"Missing column '{col}' in {manifest_path}"

    ok_records = [r for r in records if r.status == "ok"]
    assert len(ok_records) >= 5, f"Expected >= 5 readable {dataset} videos, got {len(ok_records)}"

    for rec in ok_records:
        assert rec.frame_count > 0
        assert rec.fps > 0
        assert rec.extracted_frame_count > 0
        assert rec.class_label == Path(rec.video_path).parent.name

        out_dir = Path(rec.output_dir)
        assert out_dir.is_dir()
        frames = sorted(out_dir.glob("frame_*.jpg"))
        assert len(frames) == rec.extracted_frame_count

        # Verify resized dimensions on first saved frame.
        img = cv2.imread(str(frames[0]))
        assert img is not None
        assert img.shape == (224, 224, 3), f"Unexpected shape {img.shape} in {frames[0]}"


def test_corrupted_zero_byte_and_missing_videos(tmp_path: Path) -> None:
    out_root = tmp_path / "frames"

    corrupt = tmp_path / "corrupt.avi"
    corrupt.write_bytes(b"NOT_A_VALID_AVI_FILE_1234567890")

    empty = tmp_path / "empty.avi"
    empty.write_bytes(b"")

    missing = tmp_path / "does_not_exist.avi"

    r_corrupt = vp.extract_frames_from_video(corrupt, "test", "bad_cls", out_root)
    r_empty = vp.extract_frames_from_video(empty, "test", "bad_cls", out_root)
    r_missing = vp.extract_frames_from_video(missing, "test", "bad_cls", out_root)

    assert r_corrupt.status == "error" and r_corrupt.error_message != ""
    assert r_empty.status == "error" and "Zero-byte" in r_empty.error_message
    assert r_missing.status == "error" and "not found" in r_missing.error_message.lower()
