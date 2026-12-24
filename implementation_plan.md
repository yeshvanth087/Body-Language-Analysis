# Implementation Plan — Body Language Analysis from Video

**Project Title:** Body Language Analysis from Video  
**Project Root:** `d:\BODY_LANGUAGE_ANALYSIS`  
**Status:** Updated Draft for Review — **do not begin full implementation until approved.**  
**Reference:** See [`DATASET_CATALOG.md`](DATASET_CATALOG.md) for verified dataset inventory, class lists, and structural findings.  
**Safety Policy:** Original files under `datasets/` are strictly read-only. Never modify, overwrite, or delete original datasets.

---

## 1. Hardware Configuration & Verified Environment

Verified live via `nvidia-smi` on **2026-12-23**:

| Metric | Observed Value | Notes |
|---|---|---|
| **GPU** | NVIDIA GeForce RTX 3050 (WDDM) | Ampere architecture (FP16 Tensor Cores supported) |
| **Total VRAM** | `4,094 MiB` (~4.00 GB) | Hard upper bound on GPU allocations |
| **Currently Used VRAM** | `2,160 MiB` (~2.11 GB) | Desktop / display apps running |
| **Currently Free VRAM** | **`1,934 MiB` (~1.89 GB)** | **Design local defaults around ~1.5–1.8 GB usable VRAM** |
| **NVIDIA Driver (KMD)** | `621.40` | Up-to-date driver |
| **CUDA Driver Capability (UMD)** | `13.5` | Maximum supported runtime; **not** an installed Toolkit |
| **System CUDA Toolkit (`nvcc`)** | **Not installed** | No `nvcc` on PATH and no `CUDA` Toolkit dir found |
| **Python Status** | Anaconda Python 3.14 at `C:\Users\yesth\anaconda3\python.exe` | Store alias on `PATH` for `python.exe`; recommend dedicated **Python 3.11** Conda env for PyTorch + MediaPipe wheel compatibility |

---

## 2. Compute Strategy (Local RTX 3050 + Google Colab)

1. **Local Role (RTX 3050 4 GB):** Development, dataset preprocessing, MediaPipe pose extraction (CPU), unit/smoke testing, inference, and small-to-medium training runs (8–12 class subsets, LSTM, lightweight ST-GCN, frozen-backbone EMOTIC).
2. **Automatic Device Detection & CPU Fallback:** Every training and inference script resolves device via a shared utility (`src/utils/device.py`):
   - Selects `cuda` only if `torch.cuda.is_available()` **and** free VRAM meets the phase threshold; otherwise logs a warning and falls back cleanly to `cpu`.
3. **Mandatory Pre-Install GPU Verification (Run Before Installing PyTorch):**
   ```python
   import torch

   print("CUDA Available:", torch.cuda.is_available())

   if torch.cuda.is_available():
       print("GPU:", torch.cuda.get_device_name(0))
       print("Total VRAM:",
             round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2), "GB")
   ```
   > **Note:** In this session, `C:\Users\yesth\anaconda3\python.exe` could not be executed inside the sandbox (`Access is denied`). Run this check in your Anaconda Prompt first to confirm whether PyTorch is already installed, then proceed with a compatible wheel.
4. **PyTorch Installation Strategy (No CUDA Toolkit 13.5 Assumption):**
   - Do **not** install CUDA Toolkit 13.5 locally. PyTorch pip/conda wheels bundle their own CUDA runtime compatible with driver capability 13.5 (e.g., official PyTorch CUDA 12.6 / 12.8 build such as `cu126` or `cu128` — check latest stable index at install time).
   - Do **not** install packages until the existing Conda environment and `requirements.txt` (currently an empty **directory**, not a file!) are inspected and fixed.
5. **Runtime Free-VRAM Preflight Check (Before Every Training Run):**
   - Query `free_bytes, total_bytes = torch.cuda.mem_get_info(0)` in addition to `nvidia-smi`.
   - Abort early or auto-reduce batch size / fall back to CPU if `free_bytes` is below the task minimum (with desktop apps open, budget for **≤ 1.5–1.8 GB** active PyTorch usage).
6. **Memory-Safe Training Defaults:**
   - **Mixed Precision (AMP):** `torch.amp.autocast("cuda", dtype=torch.float16)` + `torch.amp.GradScaler("cuda")` (disabled automatically on CPU).
   - **Configurable via YAML:** `batch_size`, `grad_accum_steps`, `seq_len`, `img_size`, `num_workers`, `pin_memory`, `use_amp`.
   - **OOM Guard:** Optional `try/except torch.cuda.OutOfMemoryError` wrapper that calls `torch.cuda.empty_cache()`, prints peak allocated/reserved MB, and suggests reducing `batch_size` or `seq_len`.
   - **No VRAM Hogging:** Disable unused hooks, avoid loading whole video tensors onto GPU, use `inference_mode()` during evaluation, and clear caches between models during multi-model inference.
7. **Google Colab Portability (Larger Runs):**
   - Separate config profiles: `configs/local_rtx3050.yaml` vs. `configs/colab_t4.yaml` (all dataset paths relative to a configurable `DATA_ROOT` env var — zero hardcoded `d:\` paths in Python modules).
   - Preprocessed compact artifacts (`.npz` pose features, NTU tensors, EMOTIC CSV manifests) can be uploaded to Google Drive for fast Colab training.
   - Checkpoint saving/resuming (`last.pt`, `best.pt`, optimizer & scaler state, epoch) to survive Colab session timeouts.

---

## 3. Estimated GPU Memory Requirements & Recommended Configurations

> Estimates include PyTorch CUDA context (~350–500 MB on Windows WDDM), model weights, gradients, AdamW optimizer states, and activations with **FP16 AMP enabled**.  
> **Local Safe Ceiling:** ~**1.8 GB** (with ~2.1 GB used by desktop apps) | ~**3.5 GB** (if desktop GPU apps are closed).

| Pipeline / Model | Task & Scale | Est. VRAM (Local Config) | Fits ~1.9 GB Free? | Recommended Local Config (RTX 3050) | Recommended Colab Config (T4 16 GB) |
|---|---|---:|:---:|---|---|
| **Video Decoding + MediaPipe Pose** | Frame sampling + 33-landmark pose extraction | **~0 GB** (CPU) | Yes | CPU multiprocessing (`workers=2–4`), OpenCV + MediaPipe | CPU / parallel batches |
| **Body Feature Extraction** | Angles, distances, velocity, posture stats | **~0 GB** (CPU/NumPy) | Yes | CPU vectorized NumPy → `.npz` | Same |
| **UCF101 Action LSTM** *(separate pipeline)* | 10–12 classes, input `(B, T, F)` pose features | **~0.55–0.85 GB** | Yes | `hidden=128`, `layers=2`, `seq_len=32`, `batch=16` (`grad_accum=2`), AMP | `hidden=256`, `layers=2–3`, `seq_len=64`, `batch=64`, up to 101 classes |
| **HMDB51 Action LSTM** *(separate pipeline)* | 10–12 classes, input `(B, T, F)` pose features | **~0.55–0.85 GB** | Yes | `hidden=128`, `layers=2`, `seq_len=32`, `batch=16` (`grad_accum=2`), AMP | `hidden=256`, `layers=2–3`, `seq_len=64`, `batch=64`, all 51 classes (3 splits) |
| **NTU RGB+D Skeleton Model** *(lightweight ST-GCN / BiGRU)* | 10–12 classes (initial) → 60 classes (full) | **~0.75–1.35 GB** | Yes | `C=3`, `T=48–64`, `V=25`, `M=2`, `batch=8` (`grad_accum=4`), compact channels (32→64→128), AMP | Full ST-GCN / CTR-GCN, `T=64`, `batch=32–64`, all 60 classes (CS & CV) |
| **EMOTIC Baseline (Frozen Backbone)** | 26 categories + 3 VAD, dual-branch (body + context) | **~1.1–1.7 GB** | Yes *(tight)* | `MobileNetV3-Small` or `ResNet18`, `img_size=224`, **frozen backbone** (train fusion/head first), `batch=8` (`grad_accum=4`), AMP | `ResNet50` / `ConvNeXt-Tiny`, end-to-end fine-tune, `batch=32–64` |
| **EMOTIC Fine-Tune (End-to-End ResNet50)** | 26 categories + 3 VAD, full gradient update | **~2.6–4.2 GB** | **No** (risk of OOM with desktop open) | Run only with desktop apps closed (`batch=4`, `grad_accum=8`, gradient checkpointing) — **prefer Colab** | Recommended on Colab T4 (`batch=32`, AMP) |
| **Integrated Inference Pipeline** | MediaPipe (CPU) + LSTM + optional NTU/EMOTIC | **~0.7–1.4 GB** | Yes *(sequential GPU)* | `inference_mode()`, AMP, single clip/batch=1; unload unused models or run EMOTIC every *k* frames | All models loaded simultaneously |

**Recommendation for Local Training:** Close GPU-heavy desktop apps (browsers with hardware acceleration, Electron apps) before EMOTIC training to raise usable VRAM from ~1.9 GB toward ~3.2–3.5 GB.

---

## 4. Dataset Strategy & Initial Class Subsets

### 4.1 Action Recognition — Separate UCF101 & HMDB51 Pipelines (8–12 Classes)

Both datasets are trained and evaluated in **separate** experimental pipelines (separate manifests, pose caches, models, metrics, and checkpoints) before expanding to more classes.

**Proposed Initial UCF101 Subset (10 body-language / full-body motion classes — all verified in `DATASET_CATALOG.md`):**
- `BodyWeightSquats` (112), `BoxingPunchingBag` (163), `Drumming` (161), `Fencing` (111), `JumpingJack` (123), `Lunges` (127), `Punch` (160), `PushUps` (102), `TaiChi` (100), `WritingOnBoard` (152) → **1,311 `.avi` clips** *(optional +2 hand-to-face gestures: `ApplyEyeMakeup` (145), `BrushingTeeth` (131) → 12 classes, 1,587 clips)*.
- Split strategy: Stratified 70/15/15 train/val/test saved to `extracted_features/manifests/ucf101_subset.csv` until official `ucfTrainTestlist` is added (group by clip prefix to avoid same-video-group leakage!).

**Proposed Initial HMDB51 Subset (10–12 social / posture / gesture classes — all verified in `DATASET_CATALOG.md`):**
- Core 10: `clap`, `hug`, `laugh`, `punch`, `run`, `sit`, `smile`, `stand`, `walk`, `wave` → per official split: **700 train / 300 test** (1,000 clips used).
- Optional +2 (12 classes): `shake_hands`, `talk` → per official split: **840 train / 360 test** (1,200 clips used).
- Uses official HMDB51 **Split 1** (`testTrainMulti_7030_splits/*_test_split1.txt`) first; expand to Splits 2 & 3 after validation.
- Prerequisite: Extract the needed class `.rar` files (or all 51) into a separate folder (e.g., `extracted_features/hmdb51_videos/<class>/`) so original `.rar` archives under `datasets/HMDB51/hmdb51_org/` remain untouched.

### 4.2 NTU RGB+D 60 Skeleton Pipeline (Separate)
- Uses existing read-only module [`src/ntu_skeleton_preprocessing.py`](src/ntu_skeleton_preprocessing.py) reading directly from `datasets/NTU_RGBD/nturgb+d_skeletons/` (56,880 `.skeleton` files, 25 joints/body).
- Phase 7 starts by scanning & filtering empty/no-body sequences (159 files < 500 B flagged) and building a clean manifest.
- Initial local experiment: 10–12 body-language-relevant actions (e.g., `A008` sitting down, `A009` standing up, `A010` clapping, `A022` cheer up, `A023` hand waving, `A031` pointing, `A034` rub hands, `A035` nod head/bow, `A036` shake head, `A037` wipe face, `A040` cross hands, `A043` falling) → expand to all 60 classes (Cross-Subject & Cross-View) on Colab.

### 4.3 EMOTIC Contextual Emotion Pipeline
- **Current Inspection Status (re-checked 2026-12-23):**
  - **Present:** 23,185 `.jpg` images at `datasets/EMOTIC/emotic/emotic/` and `Annotations.mat` (CVPR 2017 MATLAB v5 format) + MATLAB demo scripts + structure PDF at `datasets/EMOTIC/Annotations/Annotations/`.
  - **Missing from workspace:** PAMI baseline pretrained weights (`.pth`/`.pt`/`.h5`), supplied Python architecture code, and inference notebook (`.ipynb`). Both `models/` and `notebooks/` are empty.
- **Execution Branch:**
  - **Path A (if PAMI baseline resources & weights are placed in `models/` & `notebooks/`):** Inspect architecture, verify weights, adapt batch size/AMP/device selection for RTX 3050 4 GB VRAM, and run inference/evaluation first.
  - **Path B (if weights remain unavailable):** Implement a 4 GB-friendly PyTorch dual-branch EMOTIC model (body-crop branch + full-context branch → 26 discrete emotion logits + 3 continuous Valence/Arousal/Dominance outputs) trained directly from `Annotations.mat` via `scipy.io.loadmat` (starting with lightweight frozen backbone locally, full ResNet50 fine-tuning on Colab).

---

## 5. Development Order (12 Independent, Tested Phases)

Each phase must pass its own test suite before moving to the next phase.

| Phase | Name | Status | Scope & Key Deliverables | Independent Verification / Test |
|---:|---|:---:|---|---|
| **1** | **Dataset Inspection** | **Done** | Verified UCF101, HMDB51, EMOTIC, NTU RGB+D; created `DATASET_CATALOG.md` | All counts, classes, split alignments, formats documented |
| **2** | **Environment Configuration** | Pending | Replace `requirements.txt/` dir with real file; create Conda Python 3.11 env; run pre-install GPU check; install compatible PyTorch (no CUDA Toolkit 13.5 assumption); add `src/utils/device.py` + `configs/local_rtx3050.yaml` + `configs/colab_t4.yaml` | `pytest tests/test_env_device.py`: CUDA detection, CPU fallback, `mem_get_info()` report, YAML config validation |
| **3** | **Video Preprocessing** | Pending | Extract HMDB51 subset (into separate folder, originals untouched); build UCF101 & HMDB51 subset manifests; implement `src/data/video_preprocessor.py` (OpenCV frame sampling, resizing, FPS normalization, corrupt-video skipping) | `pytest tests/test_video_preprocessing.py`: sample decode, frame count/shape, no train/test leakage, corrupt-file handling |
| **4** | **MediaPipe Pose Detection** | Pending | Implement `src/features/pose_extractor.py` (33 landmarks × `[x, y, z, visibility]`, detection confidence thresholds, missing-frame interpolation, batch caching to `.npz` in `extracted_features/poses/`) | Test on 10 sample clips across UCF101/HMDB51: landmark shapes, NaN-free outputs, overlay sanity check |
| **5** | **Body Feature Extraction** | Pending | Implement `src/features/body_features.py`: joint angles, torso lean, shoulder/arm openness, crossed-arm & hand-to-face proximity, bounding aspect ratio, joint velocities & movement energy → fixed-length `(T, F)` feature sequences | `pytest tests/test_body_features.py`: output shapes, invariant checks (translation/scale), zero-pose edge case |
| **6** | **LSTM Action Recognition** | Pending | Separate pipelines for **UCF101** (`src/models/action_lstm.py`, `src/training/train_ucf101_lstm.py`) and **HMDB51** (`src/training/train_hmdb51_lstm.py`); AMP, grad accumulation, OOM guard, checkpoints, Colab notebook export | 1-epoch overfit smoke test + validation accuracy/Macro-F1/confusion matrix on 10–12 classes; verify CPU fallback |
| **7** | **NTU Skeleton Processing** | Pending | Run `src/ntu_skeleton_preprocessing.py scan` to create clean manifest & exclude empty sequences; export subset `.npz` to `extracted_features/ntu60/`; implement PyTorch `NTUDataset` + lightweight ST-GCN/BiGRU trainer (`src/training/train_ntu.py`) | `pytest tests/test_ntu_preprocessing.py` (valid, multi-body, empty `.skeleton`, normalization, read-only check) + CS/CV baseline eval |
| **8** | **EMOTIC Preprocessing** | Pending | Parse `Annotations.mat` via `scipy.io.loadmat` (verify exact train/val/test counts, all 26 categories, VAD range 1–10, multi-annotator handling); handle double-nested paths via config; export clean CSV/Parquet manifests to `extracted_features/emotic/` | `pytest tests/test_emotic_loader.py`: 100% resolved image paths, valid bboxes (`x1<x2`, `y1<y2`), valid target tensors |
| **9** | **EMOTIC Emotion Recognition** | Pending | Use supplied PAMI weights/architecture if provided, else train VRAM-optimized dual-branch PyTorch baseline (`src/models/emotic_net.py`, `src/training/train_emotic.py`) with weighted BCE (26 cats) + Smooth-L1/MSE (VAD), AMP, frozen-backbone stage + Colab config | Smoke test batch fits < 1.8 GB VRAM; evaluate 26-class **mAP** and VAD **MAE/RMSE** on `val`/`test` |
| **10** | **Model Integration** | Pending | Build `src/inference/pipeline.py` uniting MediaPipe pose → body metrics → UCF101/HMDB51 LSTM action probs → optional NTU skeleton action → EMOTIC emotion categories & VAD; temporal EMA smoothing; sequential VRAM management | End-to-end test on 5 unseen videos (single person, multi-person, 0 person, short clip) + FPS & peak VRAM log |
| **11** | **CLI Implementation** | Pending | Build `src/cli.py` (`argparse`/`typer`): commands for `analyze-video`, `batch-analyze`, `check-env`, `train`, `eval`; outputs annotated `.mp4` + structured `.json`/`.csv` report | CLI smoke tests on valid video, missing file, `--device cpu`, `--device cuda` |
| **12** | **Streamlit Application** | Pending | Build `app/streamlit_app.py`: upload video, select enabled models & device (`auto`/`cuda`/`cpu`), live progress bar, play annotated output, timeline charts (action probabilities, posture energy, VAD over time), download JSON/CSV | Manual UI check with short video + error-state check (invalid file / oversized clip) |

---

## 6. Proposed Target Directory Structure

```text
d:\BODY_LANGUAGE_ANALYSIS\
├── configs/
│   ├── local_rtx3050.yaml             # 4 GB VRAM-safe defaults (AMP, small batches, 10–12 classes)
│   └── colab_t4.yaml                  # Larger batch sizes, full classes, Drive paths
├── src/
│   ├── ntu_skeleton_preprocessing.py  # [CREATED] Read-only NTU .skeleton parser & preprocessor
│   ├── utils/
│   │   ├── device.py                  # Auto CUDA detection, CPU fallback, mem_get_info(), OOM guard
│   │   ├── config.py                  # YAML loader & path validator
│   │   └── metrics.py                 # Accuracy, Macro-F1, mAP, MAE/RMSE, confusion matrix
│   ├── data/
│   │   ├── video_preprocessor.py      # Phase 3: UCF101/HMDB51 manifests & frame sampling
│   │   ├── ntu_dataset.py             # Phase 7: PyTorch Dataset for preprocessed NTU .npz
│   │   └── emotic_loader.py           # Phase 8: Annotations.mat parser & dual-crop Dataset
│   ├── features/
│   │   ├── pose_extractor.py          # Phase 4: MediaPipe Pose extraction & caching
│   │   └── body_features.py           # Phase 5: Angles, openness, lean, velocity, proximity
│   ├── models/
│   │   ├── action_lstm.py             # Phase 6: Configurable LSTM classifier (UCF101 & HMDB51)
│   │   ├── ntu_skeleton_net.py        # Phase 7: Lightweight ST-GCN / BiGRU for 25-joint NTU
│   │   └── emotic_net.py              # Phase 9: Dual-branch body+context emotion model
│   ├── training/
│   │   ├── train_ucf101_lstm.py       # Separate UCF101 trainer
│   │   ├── train_hmdb51_lstm.py       # Separate HMDB51 trainer
│   │   ├── train_ntu.py               # Separate NTU RGB+D trainer
│   │   └── train_emotic.py            # EMOTIC trainer (with AMP & frozen-backbone stage)
│   ├── inference/
│   │   ├── pipeline.py                # Phase 10: Integrated multi-modal analyzer
│   │   └── visualizer.py              # Annotated video overlay renderer
│   └── cli.py                         # Phase 11: Command-line interface
├── app/
│   └── streamlit_app.py               # Phase 12: Streamlit UI
├── tests/                             # Independent pytest suite per phase
├── notebooks/                         # EDA + Colab training notebooks
├── extracted_features/                # All derived caches, extracted HMDB51 subset, manifests
├── models/                            # Checkpoints (local & imported pretrained weights)
└── results/                           # Metrics JSON/CSV, plots, annotated demo videos
```

---

## 7. Verification & Acceptance Checklist (Before Starting Phase 2)

Please confirm the following before implementation begins:

1. **Run the GPU check snippet** above in your Anaconda Prompt and share the output (also confirm whether you want a fresh `conda create -n bodylang python=3.11` env).
2. **Replace `requirements.txt/` directory** — confirm you're okay with removing the empty directory `d:\BODY_LANGUAGE_ANALYSIS\requirements.txt` and creating a real `requirements.txt` file.
3. **Confirm initial class subsets** — approve (or adjust) the proposed 10–12 classes for UCF101, HMDB51, and NTU RGB+D.
4. **HMDB51 extraction target** — confirm extracting HMDB51 `.rar` archives into `extracted_features/hmdb51_videos/` (leaving originals untouched).
5. **EMOTIC baseline resources** — let me know if you will place the PAMI baseline weights & notebook into `models/` and `notebooks/`, or if we should proceed with Path B (PyTorch dual-branch baseline trained from `Annotations.mat`).
6. **Confirm Phase 2 start** — approve moving into Phase 2 (Environment Configuration) only.
