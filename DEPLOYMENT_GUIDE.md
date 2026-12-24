# Cloud Deployment Guide — Kinesis AI (Body Language Analysis from Video)

This guide documents the complete deployment-readiness audit, configuration changes, **Streamlit Community Cloud** setup steps, **CPU vs GPU hosting assessment**, and known cloud considerations for this project.

---

## 1. Deployment Audit Summary

### Entrypoint
- **Cloud entrypoint:** [`app.py`](app.py) (repo root) — delegates cleanly to [`app/streamlit_app.py`](app/streamlit_app.py) via `runpy.run_path`.
- Both commands work identically:
  - `streamlit run app.py` *(recommended for cloud deployment)*
  - `streamlit run app/streamlit_app.py`

### Required Model Weights (`models/` — 24.6 MB total)
All 5 trained inference checkpoints are small enough to commit directly to GitHub (well under GitHub's 100 MB per-file limit, no Git LFS required):

| File | Size | Role | Required for Video Analysis? |
|---|---:|---|:---:|
| `models/mediapipe/pose_landmarker_full.task` | 8.96 MB | MediaPipe 33-joint Pose Landmarker (`auto_download=False` at inference) | Yes |
| `models/action_lstm_ucf101.pt` | 2.57 MB | UCF101 BiLSTM action classifier (5 classes) | Yes |
| `models/action_lstm_hmdb51.pt` | 2.57 MB | HMDB51 BiLSTM action classifier (5 classes) | Yes |
| `models/emotic_dual_branch.pt` | 8.50 MB | Dual-branch EMOTIC CNN (`pretrained=False` at inference — no ImageNet download) | Yes |
| `models/ntu_skeleton_net.pt` | 1.99 MB | NTU RGB+D 60 XSub 25-joint BiGRU skeleton classifier (10 classes) | Optional (Skeleton Lab) |

> **Optional NTU 3D Demo Cache:** The interactive **NTU RGB+D 3D Skeleton Lab** reads `extracted_features/ntu60/ntu_sub10_p100.npz` (25.31 MB). Because `extracted_features/` is excluded in `.gitignore`, the app gracefully defaults to **Uploaded Video Pose Skeleton** on cloud hosts when that `.npz` cache is absent. If you want the interactive NTU lab enabled online, explicitly force-add **only** that single file (`git add -f extracted_features/ntu60/ntu_sub10_p100.npz`).

### Cross-Platform & Cloud Fixes Applied
- **Removed local `+cu132` tag from `requirements.txt`** so Linux PyPI builds succeed cleanly.
- **Added `packages.txt`** with Debian system libraries required by `opencv-contrib-python`, `mediapipe`, `sounddevice`, PyTorch OpenMP, and `ffmpeg`.
- **Added `app.py` and `app/__init__.py`** so root-level execution never conflicts with `from app import ...` package imports.
- **Removed hardcoded `address = "127.0.0.1"`, `port = 8501`, and `fileWatcherType = "poll"`** from `.streamlit/config.toml` so cloud reverse proxies can bind `$PORT` and host automatically. Added `headless = true`, `enableXsrfProtection = true`, and `maxUploadSize = 200`.
- **Rewrote video decoding in `src/body_language_pipeline.py`** to stream frames via `cap.grab()`/`cap.read()`, keeping only sampled display frames (capped at `max_display_width=960`) and 24 LSTM frames (resized straight to `224x224`) in memory instead of loading entire raw videos into RAM. Added `gc.collect()` alongside `torch.cuda.empty_cache()` after unloading each model.
- **Added guaranteed temporary upload cleanup** (`ui_services.cleanup_temp_upload()`) inside a `try / finally` block in `app/streamlit_app.py`, strictly scoped to `bodylang_upload_*` directories inside the OS temp folder.
- **Removed hardcoded `"RTX 3050"` KPI text** in `app/streamlit_app.py` so any detected GPU name (or `"CPU"`) is reported accurately.
- **Guarded all `torch.cuda.mem_get_info(0)` calls** with `try / except RuntimeError` for safe CPU fallback on virtualized/shared cloud drivers.
- **Verified zero network downloads during inference:** MediaPipe runs with `auto_download=False`, EMOTIC runs with `pretrained=False`, and all `torch.load(...)` calls specify `map_location="cpu"` before moving to the selected device.
- **Preserved all original datasets & model weights** and kept the **Midnight Plum + Royal Purple + Rose Gold** theme intact.

### Verified Third-Party Imports
`streamlit`, `torch`, `torchvision`, `cv2` (`opencv-contrib-python`), `mediapipe`, `numpy`, `pandas`, `scipy`, `sklearn` (`scikit-learn`), `yaml` (`PyYAML`), `matplotlib`, `PIL` (`Pillow`). *(Note: `mediapipe>=1.5.0` explicitly requires `opencv-contrib-python`, so do not add `opencv-python` alongside it.)*

---

## 2. Deploy to Streamlit Community Cloud

### Step 1 — Push a Clean Repository to GitHub
```powershell
git init
git add .
git status
```
Before committing, verify in `git status`:
- `datasets/`, `extracted_features/`, `results/`, `.venv/`, `__pycache__/`, `.env`, and `.streamlit/secrets.toml` are **NOT** staged.
- `app.py`, `app/`, `src/`, `configs/`, `.streamlit/config.toml`, `requirements.txt`, `packages.txt`, `.gitignore`, `README.md`, `DEPLOYMENT_GUIDE.md`, and all 5 files under `models/` **ARE** staged.

```powershell
git commit -m "Prepare Kinesis AI for cloud deployment"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

### Step 2 — Configure Streamlit Community Cloud
1. Sign in to [share.streamlit.io](https://share.streamlit.io) and click **Create app**.
2. Select your GitHub repository and branch (`main`).
3. Set **Main file path** to **`app.py`**.
4. Open **Advanced settings** and select **Python 3.11 or 3.12** *(strongly recommended over Python 3.14 for widest prebuilt Linux wheel compatibility across PyTorch, MediaPipe, and OpenCV)*.
5. No environment variables or secrets are required for inference.
6. Click **Deploy!**

Streamlit Community Cloud automatically reads:
- `packages.txt` → installs `libgl1`, `libglib2.0-0`, `libsm6`, `libxext6`, `libxrender1`, `libgomp1`, `libportaudio2`, and `ffmpeg`.
- `requirements.txt` → installs Python dependencies.
- `.streamlit/config.toml` → applies the Midnight Plum + Royal Purple + Rose Gold theme and upload limit.

---

## 3. CPU vs GPU Hosting Assessment

**Does the full AI inference pipeline require a GPU host?**

**No — not for low-to-moderate traffic.** Every model in this project was intentionally engineered for 4 GB VRAM and is compact on disk (**24.6 MB total**):

| Pipeline Component | Model Size | Inference Complexity | Works on CPU Cloud? |
|---|---:|---|---|
| MediaPipe Pose Landmarker (full) | 8.96 MB | Always runs on CPU (XNNPACK) | Yes — fast |
| UCF101 & HMDB51 BiLSTMs | 2.57 MB each | 24-frame × 70-dim sequence | Yes — < 0.2 s |
| EMOTIC Dual-Branch (MobileNetV3-Small) | 8.50 MB | 6–10 sampled frames | Yes — ~1–4 s |
| NTU RGB+D BiGRU (optional) | 1.99 MB | 48-frame × 150-dim sequence | Yes — < 0.1 s |

| Platform | Compute | RAM / Disk | Best For |
|---|---|---|---|
| **Streamlit Community Cloud (Free)** | Shared CPU | ~1–2.7 GB RAM, ephemeral disk | Portfolio demos, personal/academic showcases, short clips (5–30 s) |
| **Hugging Face Spaces (CPU Basic / Docker)** | 2 vCPU (free) or T4 GPU (paid) | 16 GB RAM (free) | More RAM headroom; supports custom Dockerfile using PyTorch CPU wheels to shrink image size |
| **Render / Railway (Docker)** | Dedicated CPU | Configurable | Small teams, persistent volumes for saving `results/` history |
| **GPU Hosts (Modal, RunPod, GCP Cloud Run GPU, AWS EC2 G4dn)** | NVIDIA T4 / L4 | 16+ GB VRAM | High concurrency, long HD video batches, fast annotated rendering, or cloud model retraining |

**Recommendation:** Start on **Streamlit Community Cloud (CPU)** or **Hugging Face Spaces (CPU Basic, 16 GB RAM)**. Move to a **GPU host** only if you need concurrent multi-user video analysis, clips longer than ~2 minutes at high frame rates, or retraining on full datasets.

---

## 4. Security & Responsible-AI Checklist
- Raw datasets (`datasets/`), derived features (`extracted_features/`), logs/results (`results/`), virtual environments (`.venv/`), and secrets (`.env`, `.streamlit/secrets.toml`) are blocked by `.gitignore`.
- Uploaded videos are streamed to a temporary `bodylang_upload_*` folder and **deleted automatically in a `finally` block** after inference completes or errors.
- `enableXsrfProtection = true` is enabled in `.streamlit/config.toml`.
- All reports, charts, and annotated overlays preserve the ethical disclaimer: outputs describe observable movement/action classes and apparent-emotion visual cues only — **not** personality, honesty/deception, internal emotional states, or psychological/medical conditions.

---

## 5. Remaining Cloud Considerations & Troubleshooting

1. **PyTorch Linux Wheel Size on PyPI:** Default PyPI Linux `torch` wheels bundle CUDA shared libraries (~2 GB+ disk/memory during install). If Streamlit Community Cloud hits an install timeout or disk/RAM limit, switch to a Docker host (e.g., Hugging Face Spaces) that runs `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` before `pip install -r requirements.txt`.
2. **Browser Playback of Annotated MP4 (`mp4v`):** OpenCV's `mp4v` codec works universally for writing MP4 files on Windows and Linux, but Chrome/Firefox/Edge may refuse inline playback of MPEG-4 Part 2 (`mp4v`) streams. The downloadable report/summary PNG/CSV/JSON always work; if inline annotated video playback appears blank in a specific browser, re-encode with `ffmpeg -i input.mp4 -vcodec libx264 -pix_fmt yuv420p output.mp4` (`ffmpeg` is included in `packages.txt`).
3. **Ephemeral Filesystem:** On Streamlit Community Cloud, files written under `results/streamlit_runs/` are cleared whenever the app sleeps or redeploys. Users should download JSON/CSV/Markdown reports immediately after analysis.
4. **Python Version Compatibility:** Local development uses Python `3.14.6`. If any dependency lacks a Linux `cp314` wheel on your chosen cloud platform, select **Python 3.11 or 3.12** in the cloud dashboard.
5. **Local Verification Note:** This environment runs Windows, so Linux `apt` installation (`packages.txt`) and live cloud container memory limits could not be directly executed here — confirm both during the first cloud build log.
