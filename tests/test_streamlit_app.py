"""Comprehensive headless AppTest suite for the redesigned Kinesis AI dashboard."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import ui_services  # noqa: E402

APP_FILE = str(PROJECT_ROOT / "app" / "streamlit_app.py")

NAV_ITEMS = [
    ":material/space_dashboard: Dashboard",
    ":material/video_library: Video Analysis",
    ":material/directions_run: Action Recognition",
    ":material/mood: Emotion Analysis",
    ":material/accessibility: Skeleton Analysis",
    ":material/history: Analysis History",
    ":material/description: Report",
    ":material/settings: Settings",
]


def _build_mock_report(tmp_path: Path) -> dict:
    tl_csv = tmp_path / "timeline.csv"
    pd.DataFrame({
        "frame_index": [0, 1, 2, 3],
        "is_detected": [1.0, 1.0, 1.0, 1.0],
        "torso_inclination_deg": [15.0, 22.0, 28.0, 18.0],
        "l_elbow_angle_deg": [120.0, 110.0, 95.0, 118.0],
        "r_elbow_angle_deg": [122.0, 108.0, 98.0, 120.0],
        "l_hip_angle_deg": [160.0, 120.0, 90.0, 155.0],
        "r_hip_angle_deg": [162.0, 122.0, 92.0, 158.0],
        "dist_wrist_wrist": [0.4, 0.35, 0.3, 0.38],
        "body_speed_mean": [1.2, 2.5, 3.1, 1.8],
        "temp_speed_roll_mean": [1.2, 1.85, 2.27, 2.15],
    }).to_csv(tl_csv, index=False)

    emo_csv = tmp_path / "emotion_timeline.csv"
    pd.DataFrame({
        "frame_index": [0, 2],
        "person_detected": [True, True],
        "bbox": ["[10,10,100,100]", "[12,10,102,100]"],
        "top_category": ["Engagement", "Confidence"],
        "top_confidence": [0.68, 0.61],
        "valence": [6.0, 5.8],
        "arousal": [5.2, 4.9],
        "dominance": [6.4, 6.2],
    }).to_csv(emo_csv, index=False)

    md_path = tmp_path / "combined_report.md"
    md_path.write_text("# Combined Analysis Report\n\nTest body.\n", encoding="utf-8")

    return {
        "video_path": str(tmp_path / "sample.mp4"),
        "device": {"selected": "cuda", "use_amp": True},
        "runtime_sec": 1.23,
        "raw_frames": 48,
        "raw_fps": 25.0,
        "analyzed_frames": 4,
        "lstm_sampled_frames": 24,
        "pose_detection_rate": 1.0,
        "posture_summary": {
            "posture_label": "Forward/tilted lean",
            "mean_torso_inclination_deg": 20.75,
            "mean_body_speed": 2.15,
            "mean_wrist_wrist_dist": 0.36,
            "hand_to_face_ratio": 0.0,
            "movement_level": "Moderate",
        },
        "action_results": {
            "ucf101": [{"label": "Fencing", "confidence": 0.92}],
            "hmdb51": [{"label": "wave", "confidence": 0.84}],
        },
        "emotion_results": {
            "enabled": True,
            "sampled_frames": 2,
            "person_detected_frames": 2,
            "top_apparent_categories": [
                {"category": "Engagement", "mean_confidence": 0.68, "std_confidence": 0.03, "max_confidence": 0.71},
                {"category": "Confidence", "mean_confidence": 0.61, "std_confidence": 0.04, "max_confidence": 0.65},
            ],
            "mean_vad": {"valence": 5.9, "arousal": 5.05, "dominance": 6.3},
            "std_vad": {"valence": 0.1, "arousal": 0.15, "dominance": 0.1},
        },
        "outputs": {
            "timeline_csv": str(tl_csv),
            "emotion_timeline_csv": str(emo_csv),
            "report_md": str(md_path),
            "annotated_video": None,
            "combined_summary_png": None,
        },
        "disclaimer": "Does NOT infer personality, honesty, or psychological conditions.",
    }


def test_file_validation_errors() -> None:
    assert ui_services.validate_uploaded_file("clip.mp4", 1024) is None
    assert ui_services.validate_uploaded_file("clip.avi", 1024) is None
    assert ui_services.validate_uploaded_file("clip.MOV", 1024) is None
    assert "Unsupported file format" in str(ui_services.validate_uploaded_file("notes.txt", 100))
    assert "empty" in str(ui_services.validate_uploaded_file("empty.mp4", 0)).lower()
    assert "too large" in str(ui_services.validate_uploaded_file("huge.mp4", 250 * 1024 * 1024)).lower()


def test_real_history_scan() -> None:
    hist = ui_services.scan_analysis_history()
    assert isinstance(hist, list) and len(hist) >= 1
    assert all("report_path" in h and Path(h["report_path"]).is_file() for h in hist)


def test_all_8_navigation_pages_no_exceptions(tmp_path: Path) -> None:
    fake_report = _build_mock_report(tmp_path)
    at = AppTest.from_file(APP_FILE, default_timeout=25).run()
    assert not at.exception
    at.session_state["last_report"] = fake_report
    at.session_state["last_video_name"] = "sample.mp4"

    for item in NAV_ITEMS:
        at.radio(key="nav_page").set_value(item).run()
        assert not at.exception, f"Exception on '{item}': {at.exception}"

    # Verify ECharts render on Action, Emotion, and Skeleton pages.
    at.radio(key="nav_page").set_value(NAV_ITEMS[2]).run()
    assert len(at.echarts_chart) >= 4  # UCF + HMDB + comparison + movement + angles

    at.radio(key="nav_page").set_value(NAV_ITEMS[3]).run()
    assert len(at.echarts_chart) == 4  # emotion bar + 3 VAD radial gauges

    at.radio(key="nav_page").set_value(NAV_ITEMS[4]).run()
    assert len(at.echarts_chart) >= 3  # 25-joint skeleton + prediction bar + joint velocity


def test_unsupported_upload_shows_error() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=25).run()
    at.radio(key="nav_page").set_value(NAV_ITEMS[1]).run()
    at.file_uploader(key="video_uploader").upload("bad_file.txt", b"not a video").run()
    assert not at.exception
    assert any("unsupported file format" in e.value.lower() for e in at.error)


def test_upload_and_analyze_triggers_pipeline(tmp_path: Path) -> None:
    fake_report = _build_mock_report(tmp_path)
    with patch("app.ui_services.run_video_analysis", return_value=fake_report) as mock_run:
        at = AppTest.from_file(APP_FILE, default_timeout=25).run()
        at.radio(key="nav_page").set_value(NAV_ITEMS[1]).run()
        at.file_uploader(key="video_uploader").upload("demo.mp4", b"fake-bytes").run()
        at.button(key="analyze_btn").click().run()
    assert not at.exception
    assert mock_run.called
    assert len(at.success) >= 1


def test_cloud_startup_without_datasets_or_samples(tmp_path: Path) -> None:
    """Simulate Streamlit Community Cloud where datasets/, extracted_features/, and results/ are absent."""
    fake_report = _build_mock_report(tmp_path)
    with (
        patch("app.ui_services.list_sample_videos", return_value=[]),
        patch("app.ui_services.scan_analysis_history", return_value=[]),
        patch("app.ui_services.load_model_benchmarks", return_value={}),
        patch("app.ui_services.load_ntu_cache_metadata", return_value=(False, [])),
        patch("app.ui_services.run_video_analysis", return_value=fake_report) as mock_run,
    ):
        at = AppTest.from_file(APP_FILE, default_timeout=25).run()
        assert not at.exception

        # Stale/None source mode must never trigger StopIteration on Video Analysis.
        at.session_state["input_source_mode"] = "Workspace sample"
        at.radio(key="nav_page").set_value(NAV_ITEMS[1]).run()
        assert not at.exception
        assert len(at.selectbox) == 0
        assert any("no bundled sample videos" in i.value.lower() for i in at.info)

        # Uploaded-video workflow still works end-to-end without bundled samples.
        at.file_uploader(key="video_uploader").upload("cloud_clip.mp4", b"fake-bytes").run()
        at.button(key="analyze_btn").click().run()
        assert not at.exception
        assert mock_run.called
        assert len(at.success) >= 1

        # All remaining pages start cleanly with empty cloud data.
        for item in NAV_ITEMS:
            at.radio(key="nav_page").set_value(item).run()
            assert not at.exception, f"Cloud startup exception on '{item}': {at.exception}"

        # Specifically test NTU lab warning branch when cache is absent.
        at.radio(key="nav_page").set_value(NAV_ITEMS[4]).run()
        at.segmented_control(key="skel_mode").set_value("NTU RGB+D 3D Skeleton Lab").run()
        assert not at.exception
        assert len(at.warning) >= 1


def test_sample_videos_available_and_missing_file_safe(tmp_path: Path) -> None:
    """When sample videos exist, selector works normally and handles stale/missing files safely."""
    good_vid = tmp_path / "real_sample.avi"
    good_vid.write_bytes(b"video-bytes")
    fake_samples = [
        {"label": "Sample — missing", "path": str(tmp_path / "deleted.avi")},
        {"label": "Sample — present", "path": str(good_vid)},
    ]
    with patch("app.ui_services.list_sample_videos", return_value=fake_samples):
        at = AppTest.from_file(APP_FILE, default_timeout=25).run()
        at.radio(key="nav_page").set_value(NAV_ITEMS[1]).run()
        at.segmented_control(key="input_source_mode").set_value("Workspace sample").run()
        assert not at.exception
        assert len(at.selectbox) == 1
        # Missing file shows warning and keeps Analyze disabled safely.
        assert any("could not be found" in w.value.lower() for w in at.warning)
        assert at.button(key="analyze_btn").disabled is True

        # Selecting valid sample enables Analyze without errors.
        at.selectbox(key="sample_picker").set_value("Sample — present").run()
        assert not at.exception
        assert at.button(key="analyze_btn").disabled is False

        # Deselecting segmented_control (returns None) must never raise StopIteration.
        at.segmented_control(key="input_source_mode").set_value(None).run()
        assert not at.exception
