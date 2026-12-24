# Kinesis AI — Body Language Analysis from Video

A modular computer-vision and deep-learning platform that analyzes human video for **body pose landmarks**, **posture & movement kinematics**, **action recognition** (separate **UCF101** & **HMDB51** BiLSTMs plus **NTU RGB+D 60** 3D skeleton BiGRU), and **EMOTIC apparent-emotion cues** (26 discrete categories + Valence, Arousal, and Dominance on a 1–10 scale) — styled with a **Midnight Plum + Royal Purple + Rose Gold** Streamlit dashboard.

> **Ethical Notice:** Predictions describe observable visual/pose/context signals with model confidence scores only. This system does **not** infer personality, honesty/deception, actual internal emotional states, or psychological/medical conditions.

---

## Features

- **Cloud & Local Ready** — works identically on **NVIDIA GPU (CUDA + FP16 AMP)** and **CPU-only Linux cloud hosts** (Streamlit Community Cloud) with automatic CUDA detection, safe VRAM checks, streaming low-RAM video decoding, and automatic temporary upload cleanup.
- **Read-only dataset preservation** — original videos, `.rar` archives, `.mat` annotations, and `.skeleton` files under `datasets/` are never modified or deleted.
- **Compact trained weights (`models/`, 24.6 MB total)** — no runtime internet downloads (`auto_download=False` for MediaPipe, `pretrained=False` for EMOTIC).
- **Separate action & emotion reporting** — action predictions (UCF101 / HMDB51) and apparent-emotion cues (EMOTIC) are always kept strictly separate with confidence scores.
- **8-page Streamlit dashboard (`app.py`)** + **Unified CLI (`src/main.py`)** with Apache ECharts visualizations, skeleton overlay playback, and downloadable JSON/CSV/Markdown reports.

---

## Project Structure

```text
BODY_LANGUAGE_ANALYSIS/
├── app.py                            # Cloud-ready root Streamlit entrypoint
├── requirements.txt                  # PyPI-compatible runtime dependencies
├── packages.txt                      # Debian/Linux APT packages for cloud deployment
├── .gitignore                        # Excludes datasets/, caches, results/, secrets; keeps models/
├── DEPLOYMENT_GUIDE.md               # Streamlit Cloud guide & CPU vs GPU assessment
├── .streamlit/config.toml            # Cloud-safe config & Midnight Plum + Rose Gold theme
├── app/
│   ├── __init__.py                   # Package marker for clean imports
│   ├── streamlit_app.py              # 8-page Kinesis AI dashboard UI
│   ├── ui_services.py                # Thin UI adapter (validation, streaming upload, cleanup)
│   ├── ui_charts.py                  # Apache ECharts visualizations
│   ├── ui_theme.py                   # Midnight Plum + Royal Purple + Rose Gold design system
│   └── assets/logo.svg               # Custom SVG pose-skeleton brand mark
├── configs/
│   └── dataset_paths.yaml            # Centralized dataset & preprocessing config
├── src/
│   ├── main.py                       # Unified CLI inference pipeline
│   ├── cli.py                        # Utility CLI (check-env, analyze-video, analyze-image)
│   ├── body_language_pipeline.py     # Integrated streaming video analysis engine
│   ├── video_processing.py           # OpenCV frame extraction & manifests
│   ├── pose_detection.py             # MediaPipe Tasks Pose Landmarker (33 joints)
│   ├── feature_extraction.py         # 70 normalized movement & posture features
│   ├── prepare_action_subset.py      # Leak-free UCF101/HMDB51 pose-feature subset builder
│   ├── action_recognition.py         # Separate UCF101 & HMDB51 Action BiLSTM trainers
│   ├── ntu_skeleton_preprocessing.py # Read-only NTU RGB+D 60 `.skeleton` parser
│   ├── ntu_recognition.py            # NTU RGB+D 60 XSub BiGRU skeleton classifier
│   ├── emotic_preprocessing.py       # Annotations.mat -> leak-free CSVs & crops
│   ├── emotic_emotion.py             # Dual-branch EMOTIC trainer (4 GB VRAM-safe)
│   └── emotion_recognition.py        # Multi-label metrics & single-image inference
├── models/                           # Trained `.pt` weights & MediaPipe `.task` model (24.6 MB)
├── tests/                            # pytest + Streamlit AppTest suite
├── DATASET_CATALOG.md                # Full read-only dataset audit
└── implementation_plan.md            # Hardware-aware 12-phase plan & VRAM estimates
```

---

## Local Installation (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Upgrade pip & install PyTorch with CUDA 13.2 runtime (local NVIDIA GPU)
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132

# 3. Install remaining dependencies (keeps opencv-contrib-python for mediapipe>=1.5)
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 4. Verify environment, GPU & model weights
.venv\Scripts\python.exe tests\test_environment.py
.venv\Scripts\python.exe src\cli.py check-env
```

For CPU-only machines (local or Linux), replace step 2's index URL with `https://download.pytorch.org/whl/cpu`.

---

## Running the Web Application (Streamlit)

```powershell
# Recommended cloud-equivalent entrypoint
.venv\Scripts\streamlit.exe run app.py

# Direct script path also works identically
.venv\Scripts\streamlit.exe run app\streamlit_app.py
```

If binding localhost explicitly on Windows, pass `--server.address 127.0.0.1 --server.port 8501`.

### Dashboard Pages
- **Dashboard:** Live compute status, model readiness, capability cards, and recent local runs.
- **Video Analysis:** Drag-and-drop **MP4 / AVI / MOV** upload (up to 200 MB; temp files deleted automatically after processing), preview, progress indicator, and annotated output.
- **Action Recognition:** Separate UCF101 & HMDB51 BiLSTM confidence charts, comparison plot, and movement kinematics.
- **Emotion Analysis:** EMOTIC 26-category apparent-emotion scores and **Valence / Arousal / Dominance (1–10)** gauges.
- **Skeleton Analysis:** Uploaded MediaPipe 33-joint pose view + optional interactive 25-joint NTU RGB+D 3D Skeleton Lab.
- **Analysis History:** Searchable archive of real saved `combined_report.json` runs (no fabricated records).
- **Report:** Separate Action, Posture & Emotion sections with **JSON, Markdown, movement CSV, and emotion CSV** downloads.
- **Settings:** Compute device (`auto` / `cuda` / `cpu`), frame sampling, EMOTIC interval, overlay toggles, and live checkpoint inventory.

---

## Running the CLI (`src/main.py`)

```powershell
# Basic GPU-auto inference
.venv\Scripts\python.exe src\main.py --video datasets\UCF101\UCF-101\Fencing\v_Fencing_g09_c05.avi

# Explicit output dir, auto device, and skeleton landmark overlay
.venv\Scripts\python.exe src\main.py --video extracted_features\hmdb51_videos\wave\DONNIE_DARKO_wave_u_nm_np1_le_goo_8.avi --output-dir results\cli_runs --device auto --show-landmarks

# CPU-only mode without EMOTIC
.venv\Scripts\python.exe src\main.py --video datasets\UCF101\UCF-101\BodyWeightSquats\v_BodyWeightSquats_g10_c02.avi --device cpu --no-emotion
```

---

## Cloud Deployment (Streamlit Community Cloud)

See [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) for full step-by-step instructions, GitHub checklist, `packages.txt` details, CPU vs GPU hosting comparison, and troubleshooting.

Quick summary:
- Push repo to GitHub (`.gitignore` excludes `datasets/`, `extracted_features/`, `results/`, `.venv/`, and secrets while keeping `models/`).
- Deploy on [share.streamlit.io](https://share.streamlit.io) with **Main file path: `app.py`** and **Python 3.11 or 3.12**.

---

## Baseline Model Results (Verified on RTX 3050, 4 GB VRAM)

| Model | Dataset / Split | Primary Metric | Peak PyTorch VRAM |
|---|---|---|---:|
| `ActionLSTM` (pose-only, 5 classes) | UCF101 (grouped `gXX`: 90/30/45) | Acc **`66.7%`**, F1 `0.671` | `48.9 MB` |
| `ActionLSTM` (pose-only, 5 classes) | HMDB51 (official Split 1: 95/25/50) | Acc **`34.0%`**, F1 `0.342` | `48.9 MB` |
| `NTUSkeletonBiGRU` (10 classes) | NTU RGB+D 60 (official XSub: 547/133/320) | Acc **`81.25%`**, F1 `0.806` | `62.4 MB` |
| `EmoticDualBranchNet` (frozen MobileNetV3-Small) | EMOTIC (3,000 train / 800 val / 1,000 test) | **mAP `0.2457`**, micro-F1 `0.438`, VAD MAE `1.055` | `46.2 MB` |

---

## Running the Test Suite

```powershell
# Optional test dependency (not required in cloud runtime)
.venv\Scripts\python.exe -m pip install pytest>=8.0.0
.venv\Scripts\pytest.exe tests -v
```
