"""Kinesis AI — Premium dark-mode Body Language Analysis dashboard (Streamlit 1.69).

All AI models, trained weights, and inference pipelines live strictly inside `src/`
and are accessed via `app/ui_services.py`. Zero backend logic is duplicated here,
and zero fake/demo analysis results are generated.

Run with:
    .venv\\Scripts\\streamlit.exe run app\\streamlit_app.py
"""

from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import ui_charts, ui_services  # noqa: E402
from app import ui_theme as T  # noqa: E402
from src import body_language_pipeline as blp  # noqa: E402

st.set_page_config(
    page_title="Kinesis AI · Body Language Analytics",
    page_icon=":material/accessibility_new:",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_OPTIONS = [
    ":material/space_dashboard: Dashboard",
    ":material/video_library: Video Analysis",
    ":material/directions_run: Action Recognition",
    ":material/mood: Emotion Analysis",
    ":material/accessibility: Skeleton Analysis",
    ":material/history: Analysis History",
    ":material/description: Report",
    ":material/settings: Settings",
]

NAV_BY_NAME = {
    "Dashboard": NAV_OPTIONS[0],
    "Video Analysis": NAV_OPTIONS[1],
    "Action Recognition": NAV_OPTIONS[2],
    "Emotion Analysis": NAV_OPTIONS[3],
    "Skeleton Analysis": NAV_OPTIONS[4],
    "Analysis History": NAV_OPTIONS[5],
    "Report": NAV_OPTIONS[6],
    "Settings": NAV_OPTIONS[7],
}

# Inject cohesive dark AI SaaS design system CSS.
T.inject_design_system()


@st.cache_data(ttl=20)
def _cached_runtime_status() -> Dict[str, object]:
    return ui_services.get_runtime_status()


@st.cache_data(ttl=15)
def _cached_history():
    return ui_services.scan_analysis_history()


@st.cache_data(ttl=60)
def _cached_benchmarks():
    return ui_services.load_model_benchmarks()


def _navigate_to(page_name: str, report_to_load: Optional[Dict[str, object]] = None, video_label: Optional[str] = None) -> None:
    """Safely schedule a navigation change before the sidebar radio renders."""
    if report_to_load is not None:
        st.session_state["last_report"] = report_to_load
    if video_label is not None:
        st.session_state["last_video_name"] = video_label
    st.session_state["pending_nav"] = NAV_BY_NAME[page_name]


def _load_history_item(report_path: str, video_name: str) -> None:
    loaded = ui_services.load_history_report(report_path)
    if loaded is not None:
        _navigate_to("Report", report_to_load=loaded, video_label=video_name)


# Initialize session state defaults in one place.
_defaults = {
    "nav_page": NAV_OPTIONS[0],
    "pending_nav": None,
    "last_report": None,
    "last_video_name": None,
    "cfg_device": "auto",
    "cfg_interval": 3,
    "cfg_max_frames": 36,
    "cfg_emotic": True,
    "cfg_emo_every": 6,
    "cfg_landmarks": True,
    "cfg_render": True,
    "ntu_last_result": None,
}
for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# Apply deferred navigation BEFORE sidebar radio widget mounts.
if st.session_state["pending_nav"] in NAV_OPTIONS:
    st.session_state["nav_page"] = st.session_state["pending_nav"]
    st.session_state["pending_nav"] = None

status = _cached_runtime_status()
history = _cached_history()
benchmarks = _cached_benchmarks()

# ---------------------------------------------------------------------------
# SIDEBAR BRANDING & NAVIGATION
# ---------------------------------------------------------------------------
with st.sidebar:
    T.render_sidebar_brand()
    selected_nav = st.radio(
        "Workspace navigation",
        options=NAV_OPTIONS,
        label_visibility="collapsed",
        key="nav_page",
    )
    st.space("small")
    st.caption("RUNTIME")
    T.render_hardware_card(
        cuda_ok=bool(status["cuda_available"]),
        gpu_name=status["gpu_name"],  # type: ignore[arg-type]
        free_gb=float(status["free_vram_gb"]),
        total_gb=float(status["total_vram_gb"]),
        ready_models=int(status["ready_count"]),
        total_models=int(status["total_models"]),
    )
    if st.session_state.get("last_video_name"):
        st.space("small")
        st.caption(f"Active clip: `{st.session_state['last_video_name']}`")

page = selected_nav.split(" ", 1)[1] if " " in selected_nav else selected_nav

# Read active report & timeline once per run.
report = st.session_state.get("last_report")
outputs = (report.get("outputs") or {}) if isinstance(report, dict) else {}
timeline_df = (
    pd.read_csv(outputs["timeline_csv"])
    if outputs.get("timeline_csv") and Path(outputs["timeline_csv"]).is_file()
    else pd.DataFrame()
)


def _require_report_prompt() -> None:
    with st.container(border=True):
        st.markdown("**No video analysis loaded yet**")
        st.caption(
            "Upload and analyse a video, or open any completed run from Analysis History to populate this view."
        )
        c_a, c_b = st.columns([1, 1], gap="small")
        c_a.button(
            "Go to Video Analysis",
            type="primary",
            icon=":material/upload:",
            on_click=_navigate_to,
            args=("Video Analysis",),
            width="stretch",
            key=f"empty_go_video_{page}",
        )
        c_b.button(
            "Open Analysis History",
            icon=":material/history:",
            on_click=_navigate_to,
            args=("Analysis History",),
            width="stretch",
            key=f"empty_go_history_{page}",
        )


# ---------------------------------------------------------------------------
# 1. DASHBOARD
# ---------------------------------------------------------------------------
if page == "Dashboard":
    T.render_hero(
        eyebrow="AI Body Language Intelligence Platform",
        title_prefix="Multimodal Video",
        gradient_word="Analytics",
        subtitle=(
            "Analyze human posture, movement kinematics, action classes, and contextual apparent-emotion "
            "cues from video using MediaPipe Pose Landmarker, PyTorch BiLSTMs, NTU RGB+D 3D Skeleton "
            "BiGRU, and a dual-branch EMOTIC network — engineered for 4 GB VRAM GPUs."
        ),
    )

    # Quick CTA bar
    cta_l, cta_r, _ = st.columns([1.15, 1.15, 2.2], gap="small")
    cta_l.button(
        "Quick video upload",
        type="primary",
        icon=":material/upload:",
        on_click=_navigate_to,
        args=("Video Analysis",),
        width="stretch",
        key="dash_cta_upload",
    )
    cta_r.button(
        "Explore skeleton lab",
        icon=":material/accessibility:",
        on_click=_navigate_to,
        args=("Skeleton Analysis",),
        width="stretch",
        key="dash_cta_skel",
    )

    st.space("small")

    # 4 KPI Cards (100% real data from disk & runtime)
    ntu_acc = f"{float(benchmarks['ntu']['accuracy']) * 100:.1f}%" if "ntu" in benchmarks else "—"
    vram_sub = f"{status['free_vram_gb']} / {status['total_vram_gb']} GB free" if status["cuda_available"] else "CPU fallback active"
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        T.render_kpi_card("Videos analysed", str(len(history)), "Completed reports stored locally", T.ACCENT_PRIMARY)
    with k2:
        T.render_kpi_card(
            "AI models ready",
            f"{status['ready_count']} / {status['total_models']}",
            "All checkpoints verified on disk",
            T.COLOR_SUCCESS if status["ready_count"] == status["total_models"] else T.COLOR_WARNING,
        )
    with k3:
        gpu_label = "CPU"
        if status["cuda_available"] and status.get("gpu_name"):
            gpu_label = str(status["gpu_name"]).replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")[:18]
        T.render_kpi_card(
            "Compute engine",
            gpu_label,
            vram_sub,
            T.ACCENT_SECONDARY,
        )
    with k4:
        T.render_kpi_card("NTU XSub accuracy", ntu_acc, "10-class unseen-subject test", T.COLOR_SUCCESS)

    st.space("small")
    T.render_section_heading("Core AI capabilities", "Independent specialized models connected through one modular inference pipeline")

    ucf_acc = f"{float(benchmarks['ucf101']['accuracy']) * 100:.1f}%" if "ucf101" in benchmarks else "Ready"
    emo_map = f"{float(benchmarks['emotic']['test_metrics']['mAP']):.3f} mAP" if "emotic" in benchmarks else "Ready"
    o1, o2, o3 = st.columns(3)
    with o1:
        T.render_capability_card(
            title="Action Recognition",
            badge_text="PyTorch BiLSTM",
            badge_variant="purple",
            description="Dual separate pipelines for UCF101 and HMDB51 operating on 24-frame normalized pose sequences with confidence rankings.",
            stat_label="UCF101 5-Class Acc",
            stat_value=ucf_acc,
        )
    with o2:
        T.render_capability_card(
            title="Emotion Recognition",
            badge_text="EMOTIC Dual-Branch",
            badge_variant="pink",
            description="Fuses person crop and scene context to estimate 26 apparent-emotion visual cues alongside Valence, Arousal & Dominance (1–10).",
            stat_label="26-Class Test Score",
            stat_value=emo_map,
        )
    with o3:
        T.render_capability_card(
            title="Skeleton Analysis",
            badge_text="25-Joint 3D BiGRU",
            badge_variant="sage",
            description="Combines MediaPipe 33-joint video tracking with an interactive NTU RGB+D 60 3D skeleton classifier across 10 gesture classes.",
            stat_label="XSub Test Acc",
            stat_value=ntu_acc,
        )

    st.space("small")
    T.render_section_heading("Recent analysis activities", "Real runs loaded directly from your local results directory")

    if history:
        with st.container(border=True):
            for idx, item in enumerate(history[:5]):
                c_name, c_act, c_emo, c_pose, c_date, c_btn = st.columns(
                    [2.1, 1.5, 1.3, 0.85, 1.15, 0.9], vertical_alignment="center"
                )
                c_name.markdown(f"**{item['video_name']}**  \n:gray-badge[{item['source']}]")
                c_act.caption(f"Action  \n**{item['predicted_action']}**")
                c_emo.caption(f"Apparent cue  \n**{item['top_apparent_emotion']}**")
                c_pose.caption(f"Pose  \n**{item['pose_rate']:.0f}%**")
                c_date.caption(f"Analysed  \n{item['date']}")
                c_btn.button(
                    "View report",
                    key=f"dash_open_{idx}",
                    icon=":material/arrow_forward:",
                    on_click=_load_history_item,
                    args=(item["report_path"], item["video_name"]),
                    width="stretch",
                )
    else:
        st.info("No completed analysis runs found yet. Upload a video to create your first report.")

    T.render_disclaimer_banner(blp.INTEGRATION_DISCLAIMER)


# ---------------------------------------------------------------------------
# 2. VIDEO ANALYSIS
# ---------------------------------------------------------------------------
elif page == "Video Analysis":
    T.render_page_header(
        eyebrow="Inference Studio",
        title="Video Analysis",
        subtitle="Upload an MP4, AVI, or MOV clip to run pose detection, movement kinematics, action LSTMs, and EMOTIC apparent-emotion inference.",
    )

    if not status["all_inference_models_ready"]:
        st.error(
            "One or more required trained model checkpoints are missing. Check the Settings page for details.",
            title="Missing model weights",
            icon=":material/error:",
        )

    samples = ui_services.list_sample_videos()
    if samples:
        source_options = ["Upload video", "Workspace sample"]
        if st.session_state.get("input_source_mode") not in source_options:
            st.session_state["input_source_mode"] = "Upload video"
        source_mode = st.segmented_control(
            "Input source",
            options=source_options,
            default="Upload video",
            key="input_source_mode",
        ) or "Upload video"
    else:
        source_mode = "Upload video"
        st.session_state["input_source_mode"] = "Upload video"
        st.info(
            "No bundled sample videos are available in this deployment (datasets are excluded from the repository). Upload your own MP4, AVI, or MOV clip below to analyse it.",
            title="Upload a video to get started",
            icon=":material/info:",
        )

    uploaded_file = None
    selected_path: Optional[Path] = None
    display_name: Optional[str] = None
    validation_error: Optional[str] = None

    left_col, right_col = st.columns([1.25, 1.0], gap="large")
    with left_col:
        with st.container(border=True):
            T.render_section_heading(
                "Upload zone" if source_mode == "Upload video" else "Select workspace sample",
                f"Supported formats: MP4 · AVI · MOV  |  Max size: {ui_services.MAX_UPLOAD_MB} MB  |  Inference-only",
            )
            if source_mode == "Workspace sample" and samples:
                labels = [s["label"] for s in samples]
                chosen = st.selectbox("Choose a real dataset sample clip", labels, key="sample_picker")
                match = next((s for s in samples if s["label"] == chosen), None)
                if match is None:
                    st.warning("The selected sample video is no longer available. Please choose another clip or upload your own video.")
                else:
                    candidate_path = Path(match["path"])
                    if candidate_path.is_file():
                        selected_path = candidate_path
                        display_name = selected_path.name
                        size_mb = selected_path.stat().st_size / (1024 ** 2)
                        st.caption(f"Source path: `{selected_path.name}` · `{size_mb:.2f} MB`")
                    else:
                        st.warning(f"Sample file `{candidate_path.name}` could not be found on disk. Please upload a video instead.")
            else:
                uploaded_file = st.file_uploader(
                    "Drag and drop a video file here, or click Browse",
                    type=None,
                    key="video_uploader",
                )
                if uploaded_file is not None:
                    display_name = uploaded_file.name
                    size_bytes = getattr(uploaded_file, "size", None)
                    if size_bytes is None:
                        size_bytes = len(uploaded_file.getvalue())
                    size_mb = size_bytes / (1024 ** 2)
                    validation_error = ui_services.validate_uploaded_file(display_name, int(size_bytes))
                    if validation_error:
                        st.error(validation_error, title="Unsupported or invalid file", icon=":material/error:")
                    else:
                        st.progress(100, text=f"Ready to analyse · {display_name} ({size_mb:.2f} MB)")

            st.space("small")
            can_run = (
                bool(status["all_inference_models_ready"])
                and validation_error is None
                and ((uploaded_file is not None) or (selected_path is not None and selected_path.is_file()))
            )
            analyze_clicked = st.button(
                "Analyse Video",
                type="primary",
                icon=":material/play_arrow:",
                disabled=not can_run,
                width="stretch",
                key="analyze_btn",
            )

    with right_col:
        with st.container(border=True, height="stretch"):
            T.render_section_heading("Video preview", "Verify framing and subject visibility before analysis")
            if uploaded_file is not None and validation_error is None:
                st.video(uploaded_file)
            elif selected_path is not None and selected_path.is_file():
                st.video(str(selected_path))
            else:
                st.html(
                    f"""
                    <div style="height:220px;display:flex;flex-direction:column;align-items:center;justify-content:center;
                                border:1px dashed rgba(167,139,250,0.42);border-radius:12px;background:rgba(21,18,25,0.65);color:{T.TEXT_MUTED};">
                      <div style="font-size:1rem;font-weight:600;color:{T.TEXT_MAIN};margin-bottom:0.25rem;">Awaiting video input</div>
                      <div style="font-size:0.82rem;">Drop an MP4, AVI, or MOV file on the left to preview</div>
                    </div>
                    """
                )

    if analyze_clicked and can_run:
        prog = st.progress(0, text="Initializing inference pipeline...")
        staged_upload_path: Optional[Path] = None
        with st.status("Running multimodal body language analysis...", expanded=True) as status_box:
            try:
                st.write("Step 1/4 · Staging video file safely (read-only)")
                if uploaded_file is not None:
                    staged_upload_path = ui_services.save_uploaded_stream(display_name or "upload.mp4", uploaded_file)
                    target_path = staged_upload_path
                else:
                    target_path = selected_path
                assert target_path is not None
                prog.progress(20, text="Extracting frames & detecting 33 pose landmarks...")

                st.write("Step 2/4 · Running MediaPipe Pose Landmarker & kinematic features")
                st.write("Step 3/4 · Evaluating separate UCF101 & HMDB51 Action LSTMs")
                st.write("Step 4/4 · Estimating EMOTIC apparent-emotion cues & building report")

                new_report = ui_services.run_video_analysis(
                    video_path=target_path,
                    frame_interval=int(st.session_state["cfg_interval"]),
                    max_frames=int(st.session_state["cfg_max_frames"]),
                    emotion_every=int(st.session_state["cfg_emo_every"]),
                    enable_emotic=bool(st.session_state["cfg_emotic"]),
                    render_video=bool(st.session_state["cfg_render"]),
                    show_landmarks=bool(st.session_state["cfg_landmarks"]),
                    device=str(st.session_state["cfg_device"] or "auto"),
                )
                prog.progress(100, text="Analysis complete.")
                status_box.update(
                    label=f"Complete · {display_name} processed in {new_report['runtime_sec']}s ({new_report['device']['selected'].upper()})",
                    state="complete",
                    expanded=False,
                )
                st.session_state["last_report"] = new_report
                st.session_state["last_video_name"] = display_name
                _cached_history.clear()
                report = new_report
                outputs = report.get("outputs", {})
                st.success(
                    f"Completed in **{new_report['runtime_sec']}s** with **{float(new_report['pose_detection_rate']) * 100:.1f}%** pose detection.",
                    title="Analysis finished",
                    icon=":material/check_circle:",
                )
            except MemoryError:
                prog.empty()
                status_box.update(label="Out of memory", state="error", expanded=True)
                st.error(
                    "Insufficient memory for this video. Try lowering Max display frames, increasing Frame interval in Settings, or using a shorter clip.",
                    title="Memory limit reached",
                    icon=":material/error:",
                )
            except Exception as exc:  # noqa: BLE001
                prog.empty()
                status_box.update(label="Analysis failed", state="error", expanded=True)
                hint = (
                    " Try switching Compute device to CPU or lowering Max display frames in Settings."
                    if "out of memory" in str(exc).lower()
                    else ""
                )
                st.error(f"Processing error: {exc}{hint}", title="Inference failed", icon=":material/error:")
            finally:
                if staged_upload_path is not None:
                    ui_services.cleanup_temp_upload(staged_upload_path)

    if report is not None:
        st.space("small")
        T.render_section_heading(
            f"Latest output — {st.session_state.get('last_video_name')}",
            "Jump directly to any detailed analysis module",
        )
        nav_c1, nav_c2, nav_c3, nav_c4 = st.columns(4, gap="small")
        nav_c1.button("Action results", icon=":material/directions_run:", on_click=_navigate_to, args=("Action Recognition",), width="stretch", key="va_go_act")
        nav_c2.button("Emotion cues", icon=":material/mood:", on_click=_navigate_to, args=("Emotion Analysis",), width="stretch", key="va_go_emo")
        nav_c3.button("Skeleton & pose", icon=":material/accessibility:", on_click=_navigate_to, args=("Skeleton Analysis",), width="stretch", key="va_go_skel")
        nav_c4.button("Full report", type="primary", icon=":material/description:", on_click=_navigate_to, args=("Report",), width="stretch", key="va_go_rep")

        p_left, p_right = st.columns([1.1, 1.0])
        with p_left:
            with st.container(border=True):
                ann_vid = outputs.get("annotated_video")
                if ann_vid and Path(ann_vid).is_file():
                    st.video(str(ann_vid))
                else:
                    st.info("Enable annotated MP4 rendering in Settings to generate overlaid playback.")
        with p_right:
            with st.container(border=True):
                summary_png = outputs.get("combined_summary_png")
                if summary_png and Path(summary_png).is_file():
                    st.image(str(summary_png), alt="Combined three-panel summary chart", width="stretch")


# ---------------------------------------------------------------------------
# 3. ACTION RECOGNITION (+ BODY LANGUAGE SUMMARY)
# ---------------------------------------------------------------------------
elif page == "Action Recognition":
    T.render_page_header(
        eyebrow="Analysis Results · Movement & Actions",
        title="Action Recognition & Body Language",
        subtitle="Predictions from separate UCF101 and HMDB51 BiLSTMs paired with posture and kinematic movement cues. Kept strictly separate from emotion analysis.",
    )
    if report is None:
        _require_report_prompt()
    else:
        ucf_preds = report["action_results"].get("ucf101", [])
        hmdb_preds = report["action_results"].get("hmdb51", [])
        post = report["posture_summary"]
        supported = report.get("supported_classes") or {}
        uncertainty = report.get("action_uncertainty") or {}
        inter = report.get("interaction_summary") or {}
        ucf_classes = supported.get("ucf101") or []
        hmdb_classes = supported.get("hmdb51") or []
        ucf_unc = uncertainty.get("ucf101") or {}
        hmdb_unc = uncertainty.get("hmdb51") or {}
        det_rate = float(report.get("pose_detection_rate", 0.0))
        det_frames = int(post.get("detected_frames", round(det_rate * int(report.get("analyzed_frames", 0)))))

        if det_rate < 0.30:
            st.warning(
                f"Low pose detection coverage ({det_rate * 100:.1f}%, {det_frames}/{report['analyzed_frames']} frames). "
                "Action predictions and posture measurements are unreliable on frames without a clearly visible person.",
                icon=":material/warning:",
            )

        # Hero KPI row
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            if ucf_preds:
                ucf_val = "Uncertain" if ucf_unc.get("uncertain") else str(ucf_preds[0]["label"])
                ucf_sub = (
                    f"Raw top: {ucf_preds[0]['label']} ({float(ucf_preds[0]['confidence']) * 100:.1f}%)"
                    if ucf_unc.get("uncertain")
                    else f"{float(ucf_preds[0]['confidence']) * 100:.1f}% confidence"
                )
                T.render_kpi_card("UCF101 top action", ucf_val, ucf_sub, T.COLOR_WARNING if ucf_unc.get("uncertain") else T.ACCENT_PRIMARY)
            else:
                T.render_kpi_card("UCF101 top action", "—", "Unavailable", T.TEXT_MUTED)
        with k2:
            if hmdb_preds:
                hmdb_val = "Uncertain" if hmdb_unc.get("uncertain") else str(hmdb_preds[0]["label"])
                hmdb_sub = (
                    f"Raw top: {hmdb_preds[0]['label']} ({float(hmdb_preds[0]['confidence']) * 100:.1f}%)"
                    if hmdb_unc.get("uncertain")
                    else f"{float(hmdb_preds[0]['confidence']) * 100:.1f}% confidence"
                )
                T.render_kpi_card("HMDB51 top action", hmdb_val, hmdb_sub, T.COLOR_WARNING if hmdb_unc.get("uncertain") else T.ACCENT_HIGHLIGHT)
            else:
                T.render_kpi_card("HMDB51 top action", "—", "Unavailable", T.TEXT_MUTED)
        with k3:
            T.render_kpi_card("Body posture", str(post["posture_label"]), f"Torso lean: {post['mean_torso_inclination_deg']}°", T.COLOR_SUCCESS)
        with k4:
            T.render_kpi_card("Movement level", str(post["movement_level"]), f"Mean speed: {post['mean_body_speed']} norm/s", T.COLOR_WARNING)

        st.space("small")
        c_ucf, c_hmdb = st.columns(2)
        with c_ucf:
            with st.container(border=True):
                ucf_n = len(ucf_classes) if ucf_classes else "subset"
                T.render_section_heading("UCF101 BiLSTM model", f"Grouped video-split {ucf_n}-class subset (top 5)")
                if ucf_unc.get("uncertain"):
                    st.warning(
                        f"**{ucf_unc.get('status', 'Action outside supported classes / uncertain prediction.')}**  \n"
                        + " ".join(str(r) for r in (ucf_unc.get("reasons") or [])),
                        icon=":material/warning:",
                    )
                ui_charts.render_action_bar_chart(ucf_preds, "UCF101", "UCF101 top action prediction confidences", "act_ucf_bar", accent=T.ACCENT_PRIMARY)
                if ucf_preds:
                    st.dataframe(pd.DataFrame(ucf_preds), width="stretch", hide_index=True, alt="UCF101 prediction table")
                if ucf_classes:
                    st.caption(f"Supported classes ({len(ucf_classes)} of 101): {', '.join(ucf_classes)} · Does NOT include hug.")
        with c_hmdb:
            with st.container(border=True):
                hmdb_n = len(hmdb_classes) if hmdb_classes else "subset"
                T.render_section_heading("HMDB51 BiLSTM model", f"Official Split 1 {hmdb_n}-class multi-person subset (top 5)")
                if hmdb_unc.get("uncertain"):
                    st.warning(
                        f"**{hmdb_unc.get('status', 'Action outside supported classes / uncertain prediction.')}**  \n"
                        + " ".join(str(r) for r in (hmdb_unc.get("reasons") or [])),
                        icon=":material/warning:",
                    )
                ui_charts.render_action_bar_chart(hmdb_preds, "HMDB51", "HMDB51 top action prediction confidences", "act_hmdb_bar", accent=T.ACCENT_HIGHLIGHT)
                if hmdb_preds:
                    st.dataframe(pd.DataFrame(hmdb_preds), width="stretch", hide_index=True, alt="HMDB51 prediction table")
                if hmdb_classes:
                    st.caption(f"Supported classes ({len(hmdb_classes)} of 51): {', '.join(hmdb_classes)} · Kept separate from UCF101 (never merged).")

        st.info(
            "Both classifiers are closed-set subset models evaluated independently — probabilities are never merged across UCF101 and HMDB51. Actions outside a model's supported classes are flagged as uncertain when confidence/OOD checks trigger.",
            icon=":material/info:",
        )

        with st.container(border=True):
            T.render_section_heading("Confidence comparison chart", "Separate UCF101 and HMDB51 class confidence scores side by side")
            ui_charts.render_action_comparison_chart(ucf_preds, hmdb_preds)

        if inter:
            with st.container(border=True):
                max_p = int(inter.get("max_persons_detected", 0))
                two_n = int(inter.get("two_person_frames", 0))
                two_pct = float(inter.get("two_person_ratio", 0.0)) * 100.0
                T.render_section_heading(
                    "Multi-person & interaction cues",
                    f"Max persons detected: {max_p} · Two-person tracked frames: {two_n} / {report['analyzed_frames']} ({two_pct:.1f}%)",
                )
                if two_n > 0:
                    i1, i2, i3, i4 = st.columns(4)
                    with i1:
                        T.render_kpi_card("Torso distance", f"{inter.get('mean_torso_distance')} norm", f"Min: {inter.get('min_torso_distance')}", T.ACCENT_PRIMARY)
                    with i2:
                        T.render_kpi_card("Shoulder distance", f"{inter.get('mean_shoulder_distance')} norm", f"Orient cos: {inter.get('mean_torso_orient_cos')}", T.ACCENT_SECONDARY)
                    with i3:
                        T.render_kpi_card("Arm wrap score", f"{float(inter.get('mean_arm_wrap_score', 0.0)):.2f}", f"Rel speed: {inter.get('mean_rel_body_speed')} norm/s", T.ACCENT_HIGHLIGHT)
                    with i4:
                        T.render_kpi_card("Close contact", f"{float(inter.get('close_contact_ratio', 0.0)) * 100:.1f}%", f"Duration: {inter.get('close_contact_duration_sec')} s", T.COLOR_SUCCESS)
                else:
                    st.caption("Single-person scene (or <2 simultaneous skeletons detected). Two-person interaction metrics are inactive.")

        T.render_section_heading("Body language & posture indicators", f"Derived from {det_frames} / {report['analyzed_frames']} pose-detected frames ({det_rate * 100:.1f}% coverage)")
        b1, b2 = st.columns([1.2, 1.0])
        with b1:
            with st.container(border=True):
                ui_charts.render_movement_timeline_chart(timeline_df, key="act_speed_chart")
        with b2:
            with st.container(border=True):
                ui_charts.render_joint_angles_chart(timeline_df, key="act_angles_chart")


# ---------------------------------------------------------------------------
# 4. EMOTION ANALYSIS
# ---------------------------------------------------------------------------
elif page == "Emotion Analysis":
    T.render_page_header(
        eyebrow="Analysis Results · Contextual Affect",
        title="EMOTIC Apparent-Emotion Analysis",
        subtitle="Visual apparent-emotion cues inferred from person crop and scene context. Never presented as certain psychological facts or internal mental states.",
    )
    T.render_disclaimer_banner(blp.INTEGRATION_DISCLAIMER)

    if report is None:
        _require_report_prompt()
    else:
        emo = report["emotion_results"]
        if not emo.get("enabled") or not emo.get("top_apparent_categories"):
            st.info("EMOTIC apparent-emotion analysis was disabled for this run or no person bounding box was detected.")
        else:
            mv = emo["mean_vad"]
            sv = emo["std_vad"]
            top0 = emo["top_apparent_categories"][0]

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                T.render_kpi_card("Top apparent cue", str(top0["category"]), f"{float(top0['mean_confidence']) * 100:.1f}% mean score", T.ACCENT_HIGHLIGHT)
            with k2:
                T.render_kpi_card("Detected frames", f"{emo['person_detected_frames']} / {emo['sampled_frames']}", "Person-bbox frames sampled", T.COLOR_SUCCESS)
            with k3:
                T.render_kpi_card("Valence (1–10)", f"{mv['valence']:.2f}", f"Std deviation ±{sv['valence']:.2f}", T.ACCENT_PRIMARY)
            with k4:
                T.render_kpi_card("Arousal (1–10)", f"{mv['arousal']:.2f}", f"Dominance: {mv['dominance']:.2f}", T.ACCENT_SECONDARY)

            st.space("small")
            c_left, c_right = st.columns([1.25, 1.0])
            with c_left:
                with st.container(border=True, height="stretch"):
                    T.render_section_heading("Apparent-emotion category scores", "Aggregated mean, std & max confidence across sampled frames")
                    ui_charts.render_emotion_bar_chart(emo["top_apparent_categories"])
            with c_right:
                with st.container(border=True, height="stretch"):
                    T.render_section_heading("Valence · Arousal · Dominance", "Continuous affective indicators (1–10 scale)")
                    g1, g2, g3 = st.columns(3)
                    with g1:
                        ui_charts.render_vad_gauge("Valence", float(mv["valence"]), T.ACCENT_PRIMARY, "vad_gauge_v")
                    with g2:
                        ui_charts.render_vad_gauge("Arousal", float(mv["arousal"]), T.ACCENT_HIGHLIGHT, "vad_gauge_a")
                    with g3:
                        ui_charts.render_vad_gauge("Dominance", float(mv["dominance"]), T.COLOR_SUCCESS, "vad_gauge_d")
                    T.render_vad_summary_bar("Valence (positive ↔ negative cue)", float(mv["valence"]), float(sv["valence"]), T.ACCENT_PRIMARY)
                    T.render_vad_summary_bar("Arousal (calm ↔ energized cue)", float(mv["arousal"]), float(sv["arousal"]), T.ACCENT_HIGHLIGHT)
                    T.render_vad_summary_bar("Dominance (submissive ↔ controlling cue)", float(mv["dominance"]), float(sv["dominance"]), T.COLOR_SUCCESS)

            with st.container(border=True):
                T.render_section_heading("Category confidence breakdown", "Detailed statistics across person-detected frames")
                st.dataframe(
                    pd.DataFrame(emo["top_apparent_categories"]),
                    width="stretch",
                    hide_index=True,
                    alt="EMOTIC apparent-emotion confidence statistics table",
                )

            emo_csv = outputs.get("emotion_timeline_csv")
            if emo_csv and Path(emo_csv).is_file():
                with st.expander("View per-frame apparent-emotion timeline"):
                    st.dataframe(pd.read_csv(emo_csv), width="stretch", hide_index=True, alt="Per-frame EMOTIC predictions")


# ---------------------------------------------------------------------------
# 5. SKELETON ANALYSIS
# ---------------------------------------------------------------------------
elif page == "Skeleton Analysis":
    T.render_page_header(
        eyebrow="3D Pose & Kinect v2 Engine",
        title="Skeleton Analysis",
        subtitle="Inspect detected 33-joint MediaPipe video skeletons and run live 25-joint NTU RGB+D BiGRU action predictions on real unseen-subject sequences.",
    )

    default_skel_mode = "NTU RGB+D 3D Skeleton Lab" if status["ntu_ready"] else "Uploaded Video Pose Skeleton"
    skel_options = ["NTU RGB+D 3D Skeleton Lab", "Uploaded Video Pose Skeleton"]
    if st.session_state.get("skel_mode") not in skel_options:
        st.session_state["skel_mode"] = default_skel_mode
    mode = st.segmented_control(
        "Skeleton view",
        options=skel_options,
        default=default_skel_mode,
        key="skel_mode",
    ) or default_skel_mode

    if mode == "NTU RGB+D 3D Skeleton Lab":
        ntu_ok, ntu_items = ui_services.load_ntu_cache_metadata()
        if not ntu_ok or not ntu_items:
            st.warning(
                "NTU RGB+D 3D sample sequences (`extracted_features/ntu60/ntu_sub10_p100.npz`) or checkpoint (`models/ntu_skeleton_net.pt`) are not available in this deployment. Switch to **Uploaded Video Pose Skeleton** to inspect MediaPipe 33-joint skeletons from uploaded clips."
            )
        else:
            ntu_m = benchmarks.get("ntu", {})
            if ntu_m:
                k1, k2, k3, k4 = st.columns(4)
                with k1:
                    T.render_kpi_card("XSub test accuracy", f"{float(ntu_m['accuracy']) * 100:.2f}%", "Official disjoint subjects", T.COLOR_SUCCESS)
                with k2:
                    T.render_kpi_card("Macro F1 score", f"{float(ntu_m['f1_macro']):.3f}", f"Precision {float(ntu_m['precision_macro']):.3f}", T.ACCENT_PRIMARY)
                with k3:
                    T.render_kpi_card("Joints per frame", "25", "Kinect v2 3D skeleton + velocity", T.ACCENT_SECONDARY)
                with k4:
                    T.render_kpi_card("Peak VRAM", f"{ntu_m['peak_torch_allocated_mb']} MB", "10 body-language classes", T.COLOR_WARNING)

            st.space("small")
            chosen_item = None
            run_ntu = False
            with st.container(border=True):
                c_sel, c_btn = st.columns([2.6, 1.0], vertical_alignment="bottom")
                with c_sel:
                    sel_label = st.selectbox(
                        "Select a real unseen-subject NTU RGB+D test sequence",
                        options=[it["label"] for it in ntu_items],
                        key="ntu_seq_select",
                    )
                chosen_item = next((it for it in ntu_items if it["label"] == sel_label), None)
                with c_btn:
                    run_ntu = st.button(
                        "Run Skeleton Inference",
                        type="primary",
                        icon=":material/play_arrow:",
                        disabled=chosen_item is None,
                        width="stretch",
                        key="ntu_run_btn",
                    )

            if chosen_item is None:
                st.warning("Selected NTU skeleton sequence is unavailable. Choose another sequence from the list.")
                st.stop()

            # Run automatically if selection changed or user clicked Run.
            cached_ntu = st.session_state.get("ntu_last_result")
            if run_ntu or cached_ntu is None or int(cached_ntu["seq_index"]) != int(chosen_item["index"]):
                with st.spinner("Running NTUSkeletonBiGRU inference..."):
                    cached_ntu = ui_services.run_ntu_skeleton_inference(
                        int(chosen_item["index"]),
                        requested_device=str(st.session_state["cfg_device"] or "auto"),
                    )
                    st.session_state["ntu_last_result"] = cached_ntu

            top_p = cached_ntu["top_predictions"][0]
            match_ok = top_p["label"] == cached_ntu["true_class"]
            status_color = "green" if match_ok else "orange"
            status_word = "Exact match" if match_ok else "Mismatch"

            c_skel, c_pred = st.columns([1.2, 1.0])
            with c_skel:
                with st.container(border=True):
                    T.render_section_heading(
                        "Interactive 25-joint skeleton",
                        f"True: {cached_ntu['true_class']} · Subject P{cached_ntu['subject']:03d}",
                    )
                    frame_idx = st.slider(
                        "Frame scrubber",
                        min_value=0,
                        max_value=int(cached_ntu["num_frames"]) - 1,
                        value=int(cached_ntu["num_frames"]) // 2,
                        key="ntu_frame_slider",
                    )
                    ui_charts.render_kinect_skeleton_2d(
                        cached_ntu["coords_3d"][frame_idx],
                        cached_ntu["joint_names"],
                        cached_ntu["bones"],
                        frame_idx,
                    )
                    st.caption("Hover any joint to inspect its name & normalized coordinates. Sage green = hands, Rose gold = head/neck, Blush pink = torso/legs.")

            with c_pred:
                with st.container(border=True):
                    T.render_section_heading("Skeleton action predictions", "NTUSkeletonBiGRU live inference output")
                    st.markdown(f":{status_color}-badge[{status_word}]  &nbsp; Predicted: **`{top_p['label']}`** ({float(top_p['confidence']) * 100:.1f}%)")
                    ui_charts.render_action_bar_chart(
                        cached_ntu["top_predictions"],
                        "NTU BiGRU",
                        "Top 5 skeleton-based action recognition confidence scores",
                        key="ntu_pred_bar",
                        accent=T.COLOR_SUCCESS if match_ok else T.COLOR_WARNING,
                    )
                    T.render_section_heading("Most active joints", "Mean 3D joint velocity across the 48-frame clip")
                    ui_charts.render_joint_velocity_chart(cached_ntu["joint_names"], cached_ntu["mean_joint_speed"])

            cm_png = PROJECT_ROOT / "results" / "ntu_recognition" / "confusion_matrix.png"
            if cm_png.is_file():
                with st.expander("View NTU RGB+D XSub confusion matrix"):
                    st.image(str(cm_png), alt="Confusion matrix for 10-class NTU RGB+D Cross-Subject BiGRU model", width="stretch")
    else:
        if report is None:
            _require_report_prompt()
        else:
            post = report["posture_summary"]
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                T.render_kpi_card("Pose detection", f"{float(report['pose_detection_rate']) * 100:.1f}%", "33 MediaPipe landmarks", T.COLOR_SUCCESS)
            with k2:
                T.render_kpi_card("Posture cue", str(post["posture_label"]), "From torso inclination", T.ACCENT_PRIMARY)
            with k3:
                T.render_kpi_card("Torso inclination", f"{post['mean_torso_inclination_deg']}°", "Mean angle vs vertical", T.ACCENT_SECONDARY)
            with k4:
                T.render_kpi_card("Hand-to-face", f"{float(post['hand_to_face_ratio']) * 100:.1f}%", "Normalized proximity ratio", T.COLOR_WARNING)

            preview = ui_services.extract_landmark_preview_frames(outputs.get("annotated_video"), max_frames=6)
            if preview:
                with st.container(border=True):
                    T.render_section_heading("Detected skeleton frames", "Sampled overlays from the analysed video")
                    cols = st.columns(3)
                    for i, (cap_txt, rgb) in enumerate(preview):
                        with cols[i % 3]:
                            st.image(rgb, caption=cap_txt, alt=f"Detected MediaPipe pose skeleton on {cap_txt}", width="stretch")

            c1, c2 = st.columns(2)
            with c1:
                with st.container(border=True):
                    ui_charts.render_movement_timeline_chart(timeline_df, key="skel_vid_speed")
            with c2:
                with st.container(border=True):
                    ui_charts.render_joint_angles_chart(timeline_df, key="skel_vid_angles")


# ---------------------------------------------------------------------------
# 6. ANALYSIS HISTORY (100% REAL SAVED RUNS FROM DISK)
# ---------------------------------------------------------------------------
elif page == "Analysis History":
    T.render_page_header(
        eyebrow="Saved Inference Archive",
        title="Analysis History",
        subtitle="Browse real completed analysis runs stored under results/ and reopen any report instantly. No synthetic records.",
    )
    if not history:
        st.info("No saved analysis runs found yet. Analyse a video to populate history.")
    else:
        f_col1, f_col2 = st.columns([2.2, 1.0])
        search_q = f_col1.text_input("Search by video name or predicted action", placeholder="e.g. Fencing, wave, Snapchat...", key="hist_search")
        sources = sorted({str(h["source"]) for h in history})
        src_filter = f_col2.multiselect("Filter by source", options=sources, default=sources, key="hist_src_filter")

        filtered = [
            h for h in history
            if str(h["source"]) in src_filter
            and (
                not search_q.strip()
                or search_q.strip().lower() in str(h["video_name"]).lower()
                or search_q.strip().lower() in str(h["predicted_action"]).lower()
                or search_q.strip().lower() in str(h["hmdb_action"]).lower()
            )
        ]

        st.caption(f"Showing **{len(filtered)}** of **{len(history)}** completed analysis records.")
        with st.container(border=True):
            for idx, item in enumerate(filtered):
                c1, c2, c3, c4, c5, c6 = st.columns([2.2, 1.1, 1.6, 0.9, 0.85, 0.95], vertical_alignment="center")
                c1.markdown(f"**{item['video_name']}**  \n:gray-badge[{item['source']}] :violet-badge[{item['device']}]")
                c2.caption(f"Date  \n{item['date']}")
                c3.caption(f"Predicted action  \n**{item['predicted_action']}**")
                c4.caption(f"Pose  \n**{item['pose_rate']:.1f}%**")
                c5.markdown(f":green-badge[{item['status']}]")
                c6.button(
                    "View report",
                    icon=":material/description:",
                    key=f"hist_view_{idx}_{item['video_name']}",
                    on_click=_load_history_item,
                    args=(item["report_path"], item["video_name"]),
                    width="stretch",
                )


# ---------------------------------------------------------------------------
# 7. REPORT
# ---------------------------------------------------------------------------
elif page == "Report":
    T.render_page_header(
        eyebrow="Exportable Deliverable",
        title="Combined Analysis Report",
        subtitle="Structured summary keeping Action Recognition, Body Posture, and EMOTIC Apparent-Emotion outputs strictly separate.",
    )
    if report is None:
        _require_report_prompt()
    else:
        vid_label = st.session_state.get("last_video_name") or Path(str(report["video_path"])).name
        post = report["posture_summary"]
        emo = report["emotion_results"]
        bundle = ui_services.read_report_downloads(report)
        stem = Path(str(vid_label)).stem

        st.html(
            f"""
            <div class="ka-report-banner">
              <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.8rem;">
                <div>
                  <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.06em;color:{T.ACCENT_SECONDARY};font-weight:700;">Analysis Report</div>
                  <div style="font-size:1.35rem;font-weight:800;color:{T.TEXT_MAIN};margin-top:0.15rem;">{html.escape(str(vid_label))}</div>
                </div>
                <div style="display:flex;gap:0.55rem;flex-wrap:wrap;">
                  <span class="ka-pill ka-pill-purple">{report['raw_frames']} frames @ {report['raw_fps']} fps</span>
                  <span class="ka-pill ka-pill-pink">Device: {str(report['device']['selected']).upper()}</span>
                  <span class="ka-pill ka-pill-sage">Pose: {float(report['pose_detection_rate']) * 100:.1f}%</span>
                  <span class="ka-pill ka-pill-rose">Runtime: {report['runtime_sec']}s</span>
                </div>
              </div>
            </div>
            """
        )

        # Download buttons
        d1, d2, d3, d4 = st.columns(4, gap="small")
        d1.download_button("Download JSON", data=bundle["json"], file_name=f"{stem}_report.json", mime="application/json", icon=":material/data_object:", width="stretch")
        if "md" in bundle:
            d2.download_button("Download Markdown", data=bundle["md"], file_name=f"{stem}_report.md", mime="text/markdown", icon=":material/description:", width="stretch")
        if "timeline_csv" in bundle:
            d3.download_button("Movement CSV", data=bundle["timeline_csv"], file_name=f"{stem}_timeline.csv", mime="text/csv", icon=":material/table_chart:", width="stretch")
        if "emotion_csv" in bundle:
            d4.download_button("Emotion CSV", data=bundle["emotion_csv"], file_name=f"{stem}_emotion_timeline.csv", mime="text/csv", icon=":material/table_chart:", width="stretch")

        T.render_disclaimer_banner(blp.INTEGRATION_DISCLAIMER)

        # Separate Action / Posture / Emotion cards
        r_act, r_emo = st.columns(2)
        with r_act:
            with st.container(border=True, height="stretch"):
                T.render_section_heading("Section A · Action Recognition", "Kept separate from emotion estimation")
                for ds_name in ("ucf101", "hmdb51"):
                    preds = report["action_results"].get(ds_name, [])
                    if preds:
                        st.markdown(f"**{ds_name.upper()} BiLSTM**")
                        st.dataframe(pd.DataFrame(preds), width="stretch", hide_index=True, alt=f"{ds_name} report table")
        with r_emo:
            with st.container(border=True, height="stretch"):
                T.render_section_heading("Section B · Apparent Emotion (EMOTIC)", "Visual cues only — not internal state")
                if emo.get("enabled") and emo.get("top_apparent_categories"):
                    mv = emo["mean_vad"]
                    sv = emo["std_vad"]
                    T.render_vad_summary_bar("Valence", float(mv["valence"]), float(sv["valence"]), T.ACCENT_PRIMARY)
                    T.render_vad_summary_bar("Arousal", float(mv["arousal"]), float(sv["arousal"]), T.ACCENT_HIGHLIGHT)
                    T.render_vad_summary_bar("Dominance", float(mv["dominance"]), float(sv["dominance"]), T.COLOR_SUCCESS)
                    st.dataframe(
                        pd.DataFrame(emo["top_apparent_categories"]),
                        width="stretch",
                        hide_index=True,
                        alt="Apparent-emotion report table",
                    )
                else:
                    st.caption("No apparent-emotion predictions were generated for this run.")

        m_left, m_right = st.columns(2)
        with m_left:
            with st.container(border=True, height="stretch"):
                T.render_section_heading("Section C · Body Posture & Kinematics", "Normalized MediaPipe 33-joint summary")
                post_rows = pd.DataFrame([
                    {"Metric": "Posture classification", "Value": str(post["posture_label"])},
                    {"Metric": "Mean torso inclination", "Value": f"{post['mean_torso_inclination_deg']}°"},
                    {"Metric": "Movement level", "Value": str(post["movement_level"])},
                    {"Metric": "Mean body speed", "Value": f"{post['mean_body_speed']} norm/s"},
                    {"Metric": "Mean wrist–wrist distance", "Value": f"{post['mean_wrist_wrist_dist']}"},
                    {"Metric": "Hand-to-face ratio", "Value": f"{float(post['hand_to_face_ratio']) * 100:.1f}%"},
                ])
                st.dataframe(post_rows, width="stretch", hide_index=True, alt="Body posture metrics summary")
        with m_right:
            with st.container(border=True, height="stretch"):
                T.render_section_heading("Combined Visual Summary", "Rendered summary chart from pipeline")
                summary_png = outputs.get("combined_summary_png")
                if summary_png and Path(summary_png).is_file():
                    st.image(str(summary_png), alt="Combined three-panel summary chart", width="stretch")
                else:
                    st.caption("Summary image not available for this report.")

        if "md" in bundle:
            with st.expander("Preview raw Markdown report"):
                st.markdown(bundle["md"].decode("utf-8"))


# ---------------------------------------------------------------------------
# 8. SETTINGS
# ---------------------------------------------------------------------------
elif page == "Settings":
    T.render_page_header(
        eyebrow="System Configuration",
        title="Settings & Diagnostics",
        subtitle="Configure inference device, sampling resolution, overlays, and inspect verified GPU/model health.",
    )

    s_left, s_right = st.columns(2)
    with s_left:
        with st.container(border=True):
            T.render_section_heading("Inference configuration", "Applied to all new Video Analysis and Skeleton runs")
            st.segmented_control(
                "Compute device",
                options=["auto", "cuda", "cpu"],
                key="cfg_device",
                help="Auto prefers CUDA when free VRAM is sufficient, otherwise falls back cleanly to CPU.",
            )
            st.slider("Display frame interval (every Nth frame)", min_value=1, max_value=10, key="cfg_interval")
            st.slider("Max display frames", min_value=12, max_value=96, step=6, key="cfg_max_frames")
            st.toggle("Enable EMOTIC apparent-emotion model", key="cfg_emotic")
            st.slider(
                "Run EMOTIC every N sampled frames",
                min_value=2,
                max_value=12,
                disabled=not bool(st.session_state["cfg_emotic"]),
                key="cfg_emo_every",
            )
            st.toggle("Draw 33-joint pose landmarks on output video", key="cfg_landmarks")
            st.toggle("Render annotated output MP4", key="cfg_render")

    with s_right:
        with st.container(border=True, height="stretch"):
            T.render_section_heading("Hardware diagnostics", "Live PyTorch / CUDA status")
            T.render_hardware_card(
                cuda_ok=bool(status["cuda_available"]),
                gpu_name=status["gpu_name"],  # type: ignore[arg-type]
                free_gb=float(status["free_vram_gb"]),
                total_gb=float(status["total_vram_gb"]),
                ready_models=int(status["ready_count"]),
                total_models=int(status["total_models"]),
            )
            st.space("small")
            st.caption(
                f"Upload guard limit: **`{ui_services.MAX_UPLOAD_MB} MB`**  ·  "
                f"Allowed formats: **`MP4, AVI, MOV`**  ·  "
                "FP16 mixed precision enabled automatically on CUDA."
            )
            if st.button("Refresh system diagnostics", icon=":material/refresh:", key="settings_refresh"):
                _cached_runtime_status.clear()
                _cached_history.clear()
                st.rerun()

    st.space("small")
    with st.container(border=True):
        T.render_section_heading("Trained model checkpoints", "Read-only verification of all model weights under models/")
        model_rows = [
            {
                "Category": m["category"],
                "Model": m["label"],
                "Status": "Ready" if m["ready"] else "Missing",
                "Checkpoint": m["path"],
                "Role": m["description"],
            }
            for m in status["models"]  # type: ignore[union-attr]
        ]
        st.dataframe(pd.DataFrame(model_rows), width="stretch", hide_index=True, alt="Model checkpoint status inventory")
