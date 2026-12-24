# Dataset Catalog — Body Language Analysis from Video

**Project Root:** `d:\BODY_LANGUAGE_ANALYSIS`  
**Inspection Date:** 2026-12-23  
**Policy:** Read-only inspection performed. No original dataset files were modified, moved, extracted, or deleted. No videos were processed.

---

## 1. Executive Summary

| # | Dataset / Resource | Location | Status | File Count | Disk Size | Key Issue / Note |
|---|---|---|---|---:|---:|---|
| 1 | **UCF101** | `datasets/UCF101/UCF-101/` | Extracted & Ready | 13,320 `.avi` | 6.70 GB | Official `ucfTrainTestlist` splits not present |
| 2 | **HMDB51 Original Videos** | `datasets/HMDB51/hmdb51_org/` | **Not Extracted** | 51 `.rar` (0 videos) | 1.98 GB | All 51 archives still compressed as `.rar` |
| 3 | **HMDB51 Train/Test Splits** | `datasets/HMDB51/test_train_splits/testTrainMulti_7030_splits/` | Ready | 153 `.txt` | ~1 MB | 51 classes × 3 splits; matches RARs 100% |
| 4 | **EMOTIC Images** | `datasets/EMOTIC/emotic/emotic/` | Extracted (Nested) | 23,185 `.jpg` | 3.41 GB (incl. annotations) | Double-nested `emotic/emotic/` + 4 `.DS_Store` |
| 5 | **EMOTIC Annotations** | `datasets/EMOTIC/Annotations/Annotations/` | Extracted (Nested) | 1 `.mat` + MATLAB demos + PDF | 5.99 MB (`.mat`) | Double-nested + `__MACOSX/`; CVPR 2017 `.mat` format (not PAMI CSV) |
| 6 | **EMOTIC Baseline Model & Notebook** | *(expected in `models/` & `notebooks/`)* | **Missing** | 0 | 0 | No `.ipynb`, `.pth`, `.pt`, `.ckpt`, `.onnx`, or `.h5` found anywhere |
| 7 | **NTU RGB+D 60 Skeletons** | `datasets/NTU_RGBD/nturgb+d_skeletons/` | Extracted & Ready | 56,880 `.skeleton` | 13.49 GB | 159 files < 500 B (empty/no-body); no label file or missing-skeleton list |

**Total Dataset Storage on Disk:** ~25.58 GB

---

## 2. Project Directory Inspection

| Entry | Type | Status |
|---|---|---|
| `datasets/` | Directory | Contains `EMOTIC`, `HMDB51`, `NTU_RGBD`, `UCF101` |
| `extracted_features/` | Directory | Empty |
| `models/` | Directory | Empty (**missing EMOTIC baseline weights/resources**) |
| `notebooks/` | Directory | Empty (**missing EMOTIC inference notebook**) |
| `results/` | Directory | Empty |
| `src/` | Directory | Created `ntu_skeleton_preprocessing.py` |
| `requirements.txt` | **Directory (Incorrect!)** | Currently an empty **folder** instead of a pip requirements file |

---

## 3. UCF101

- **Path:** `datasets/UCF101/UCF-101/`
- **Structure:** 101 class subdirectories, 0 files at root.
- **Videos:** **13,320 `.avi` files** (0 non-`.avi` files).
- **Size:** 7,193,326,396 bytes (6.70 GB).
- **Class Balance:** Min = 100 (`PlayingViolin`, `PullUps`, `Skijet`, `TaiChi`), Max = 167 (`CricketShot`), Mean = 131.88 clips/class.
- **Missing:** Official UCF101 train/test split definitions (`ucfTrainTestlist/` with `classInd.txt`, `trainlist01..03.txt`, `testlist01..03.txt`).

<details>
<summary>All 101 UCF101 Action Classes and Video Counts</summary>

`ApplyEyeMakeup` (145), `ApplyLipstick` (114), `Archery` (145), `BabyCrawling` (132), `BalanceBeam` (108), `BandMarching` (155), `BaseballPitch` (150), `Basketball` (134), `BasketballDunk` (131), `BenchPress` (160), `Biking` (134), `Billiards` (150), `BlowDryHair` (131), `BlowingCandles` (109), `BodyWeightSquats` (112), `Bowling` (155), `BoxingPunchingBag` (163), `BoxingSpeedBag` (134), `BreastStroke` (101), `BrushingTeeth` (131), `CleanAndJerk` (112), `CliffDiving` (138), `CricketBowling` (139), `CricketShot` (167), `CuttingInKitchen` (110), `Diving` (150), `Drumming` (161), `Fencing` (111), `FieldHockeyPenalty` (126), `FloorGymnastics` (125), `FrisbeeCatch` (126), `FrontCrawl` (137), `GolfSwing` (139), `Haircut` (130), `Hammering` (140), `HammerThrow` (150), `HandstandPushups` (128), `HandstandWalking` (111), `HeadMassage` (147), `HighJump` (123), `HorseRace` (124), `HorseRiding` (164), `HulaHoop` (125), `IceDancing` (158), `JavelinThrow` (117), `JugglingBalls` (121), `JumpingJack` (123), `JumpRope` (144), `Kayaking` (141), `Knitting` (123), `LongJump` (131), `Lunges` (127), `MilitaryParade` (125), `Mixing` (136), `MoppingFloor` (110), `Nunchucks` (132), `ParallelBars` (114), `PizzaTossing` (113), `PlayingCello` (164), `PlayingDaf` (151), `PlayingDhol` (164), `PlayingFlute` (155), `PlayingGuitar` (160), `PlayingPiano` (105), `PlayingSitar` (157), `PlayingTabla` (111), `PlayingViolin` (100), `PoleVault` (149), `PommelHorse` (123), `PullUps` (100), `Punch` (160), `PushUps` (102), `Rafting` (111), `RockClimbingIndoor` (144), `RopeClimbing` (119), `Rowing` (137), `SalsaSpin` (133), `ShavingBeard` (161), `Shotput` (144), `SkateBoarding` (120), `Skiing` (135), `Skijet` (100), `SkyDiving` (110), `SoccerJuggling` (147), `SoccerPenalty` (137), `StillRings` (112), `SumoWrestling` (116), `Surfing` (126), `Swing` (131), `TableTennisShot` (140), `TaiChi` (100), `TennisSwing` (166), `ThrowDiscus` (130), `TrampolineJumping` (119), `Typing` (136), `UnevenBars` (104), `VolleyballSpiking` (116), `WalkingWithDog` (123), `WallPushups` (130), `WritingOnBoard` (152), `YoYo` (128).

</details>

---

## 4. HMDB51

### 4.1 Original Videos (`hmdb51_org/`)
- **Path:** `datasets/HMDB51/hmdb51_org/`
- **Status:** **Not extracted.** Contains **51 `.rar` archives**, 0 class directories, 0 video files.
- **Total Compressed Size:** 2,125,233,419 bytes (1.98 GB).
- **Action Required:** Extract each `<class>.rar` into a matching `<class>/` directory (using `unrar` or `7z`) before video loading. Wait for plan review before running extraction.

### 4.2 Train/Test Splits (`test_train_splits/testTrainMulti_7030_splits/`)
- **Count:** **153 `.txt` files** (51 classes × 3 official splits: `*_test_split1.txt`, `*_test_split2.txt`, `*_test_split3.txt`).
- **Consistency Check:** 100% exact class-name match between all 51 `.rar` archives and all 51 split classes (0 mismatches).
- **Line Format:** `<video_filename.avi> <split_id>` where:
  - `1` = training set (70 videos per class)
  - `2` = testing set (30 videos per class)
  - `0` = unused in that split
- **Split Totals (verified identically across Splits 1, 2, and 3):**

| Split | Files | Train (`1`) | Test (`2`) | Unused (`0`) | Total Referenced |
|---|---:|---:|---:|---:|---:|
| Split 1 | 51 | 3,570 | 1,530 | 1,666 | 6,766 |
| Split 2 | 51 | 3,570 | 1,530 | 1,666 | 6,766 |
| Split 3 | 51 | 3,570 | 1,530 | 1,666 | 6,766 |

<details>
<summary>All 51 HMDB51 Action Classes (Split 1 Breakdown)</summary>

`brush_hair` (70/30/7, 107), `cartwheel` (70/30/7, 107), `catch` (70/30/2, 102), `chew` (70/30/9, 109), `clap` (70/30/30, 130), `climb_stairs` (70/30/12, 112), `climb` (70/30/8, 108), `dive` (70/30/27, 127), `draw_sword` (70/30/3, 103), `dribble` (70/30/45, 145), `drink` (70/30/64, 164), `eat` (70/30/8, 108), `fall_floor` (70/30/36, 136), `fencing` (70/30/16, 116), `flic_flac` (70/30/7, 107), `golf` (70/30/5, 105), `handstand` (70/30/13, 113), `hit` (70/30/27, 127), `hug` (70/30/18, 118), `jump` (70/30/51, 151), `kick_ball` (70/30/28, 128), `kick` (70/30/30, 130), `kiss` (70/30/2, 102), `laugh` (70/30/28, 128), `pick` (70/30/6, 106), `pour` (70/30/6, 106), `pullup` (70/30/4, 104), `punch` (70/30/26, 126), `push` (70/30/16, 116), `pushup` (70/30/3, 103), `ride_bike` (70/30/3, 103), `ride_horse` (70/30/16, 116), `run` (70/30/132, 232), `shake_hands` (70/30/62, 162), `shoot_ball` (70/30/31, 131), `shoot_bow` (70/30/12, 112), `shoot_gun` (70/30/3, 103), `sit` (70/30/42, 142), `situp` (70/30/5, 105), `smile` (70/30/2, 102), `smoke` (70/30/9, 109), `somersault` (70/30/40, 140), `stand` (70/30/54, 154), `swing_baseball` (70/30/43, 143), `sword_exercise` (70/30/27, 127), `sword` (70/30/27, 127), `talk` (70/30/20, 120), `throw` (70/30/2, 102), `turn` (70/30/140, 240), `walk` (70/30/448, 548), `wave` (70/30/4, 104).

</details>

---

## 5. EMOTIC

### 5.1 Images
- **Path:** `datasets/EMOTIC/emotic/emotic/` *(double-nested)*
- **Subfolders & Counts:**
  - `ade20k/images/`: **432 `.jpg`** (+1 `.DS_Store`)
  - `emodb_small/images/`: **1,374 `.jpg`** (+1 `.DS_Store`)
  - `framesdb/images/`: **4,869 `.jpg`** (+1 `.DS_Store`)
  - `mscoco/images/`: **16,510 `.jpg`** (+1 `.DS_Store`)
- **Total Images:** **23,185 `.jpg` files**
- **Total EMOTIC Size (images + annotations):** 3,661,934,525 bytes (3.41 GB)

### 5.2 Annotations
- **Path:** `datasets/EMOTIC/Annotations/Annotations/` *(double-nested)*
- **Extra macOS Artifacts:** `datasets/EMOTIC/Annotations/__MACOSX/` (duplicate `._*` AppleDouble files — ignore during loading).
- **Files:**
  - `Annotations.mat` — 6,277,749 bytes (5.99 MB)
  - `demo.m`, `demo_single.m`, `displayAnnotation.m`, `displayAnnotation_multiple.m`
  - `README_demo.txt` (cites Kosti et al., CVPR 2017)
  - `README_EMOTIC_annotationsStructure.pdf` (3 pages)
- **Binary Header Verified:**
  - `MATLAB 5.0 MAT-file, Platform: MACI64, Created on: Tue Oct 31 17:08:50 2017`
  - Version bytes `0, 1` (`0x0100`), little-endian (`IM`)
  - **Python Compatibility:** Loadable directly with `scipy.io.loadmat(..., struct_as_record=False, squeeze_me=True)` (MATLAB v5, **not** HDF5 v7.3).
  - *Note:* Internal array counts inside `Annotations.mat` were not parsed in this inspection pass because sandbox permissions blocked invoking external `C:\Users\yesth\anaconda3\python.exe`. Structure below is taken directly from the bundled `README_EMOTIC_annotationsStructure.pdf` and MATLAB demo scripts.
- **Documented Schema:**
  - Top-level structs: `train`, `val`, `test`
  - Per-image fields: `filename`, `folder` (e.g. `emodb_small/images`), `image_size` (`row × col`), `original_database` (`emodb_small`/`mscoco`/`ade20k`/`framesdb`), `person` (struct array)
  - Per-person fields:
    - `body_bbox`: `[x1, y1, x2, y2]`
    - `annotations_categories`: struct with `categories` cell array (26 discrete emotion categories; `val`/`test` have multiple annotators)
    - `annotations_continuous`: struct with `valence`, `arousal`, `dominance` (1–10 scale; `val`/`test` have multiple annotators)
    - `combined_categories` *(val/test only)*: union across annotators
    - `combined_continuous` *(val/test only)*: average across annotators
    - `gender`: `'Male'` / `'Female'`
    - `age`: `'Kid'` / `'Teenager'` / `'Adult'`

### 5.3 EMOTIC Baseline Model Resources & Notebook
- **Status:** **MISSING**
- A recursive search across the entire `d:\BODY_LANGUAGE_ANALYSIS` workspace returned **0** files matching `*.ipynb`, `*.pth`, `*.pt`, `*.ckpt`, `*.onnx`, `*.h5`, `*.pkl`, `*.joblib`, `*.weights`, `*.py`, `*.yaml`, `*.yml`, `*.json`, or `*.csv`.
- **Also Note:** The user referred to "EMOTIC PAMI dataset". The bundled annotations (`Annotations.mat`, Oct 2017) correspond to the **CVPR 2017** release format rather than the later TPAMI preprocessed CSV/pickle release (though the 23,185 images match the standard EMOTIC image archive).

---

## 6. NTU RGB+D 60 Skeleton Dataset (`nturgb+d_skeletons`)

- **Path:** `datasets/NTU_RGBD/nturgb+d_skeletons/`
- **File Format:** Plain-text ASCII `.skeleton` files (Kinect v2 format).
- **Number of Sequences:** **56,880 `.skeleton` files** (14,484,726,761 bytes / **13.49 GB**).
- **Filename Pattern:** `SsssCcccPpppRrrrAaaa.skeleton`
  - **0** malformed filenames, **0** zero-byte files.
  - **17 Setups:** `S001`–`S017`
  - **3 Cameras:** `C001`–`C003`
  - **40 Subjects:** `P001`–`P040`
  - **2 Replications:** `R001`–`R002`
  - **60 Actions:** `A001`–`A060` (**exactly 948 sequences per action**)
- **Data Quality Observations:**
  - Smallest file: `S008C002P001R001A009.skeleton` (133 bytes — **43 frames, all with 0 tracked bodies**).
  - Largest file: 1,529,005 bytes.
  - **159 files < 500 bytes** (likely empty or very sparse tracking sequences; must be screened before training).
  - Official NTU RGB+D 60 missing-skeleton blacklist (`NTU_RGBD_samples_with_missing_skeletons.txt`, 302 known samples) is not included in the folder.
- **Joints per Frame:** **25 joints per tracked body** (verified across 60 sampled files `S001C001P001R001A001`–`A060`: 43 single-body, 17 multi-body in frame 1).
- **Skeleton Coordinate Format (verified across 60 sampled files):**
  - Line 1: `frame_count` (int)
  - Per frame: `body_count` (int)
  - Per body header (**10 fields**): `bodyID clipedEdges handLeftConfidence handLeftState handRightConfidence handRightState isResticted leanX leanY trackingState`
  - Per body joint count: `25`
  - Per joint (**12 fields**): `x y z depthX depthY colorX colorY orientationW orientationX orientationY orientationZ trackingState`
    - `(x, y, z)`: 3D camera-space coordinates in meters (right-handed, Kinect v2 frame; Y is up).
    - `(depthX, depthY)`: 2D depth/IR image projection (512×424).
    - `(colorX, colorY)`: 2D RGB image projection (1920×1080).
    - `(orientationW, X, Y, Z)`: joint orientation quaternion.
    - `trackingState`: `0` = NotTracked, `1` = Inferred, `2` = Tracked.
- **Available Action Labels:** `A001`–`A060` (49 single-person daily actions `A001`–`A049`, 11 two-person mutual interactions `A050`–`A060`). No label text file is bundled inside the folder; the standard NTU RGB+D 60 label dictionary is included in [`src/ntu_skeleton_preprocessing.py`](src/ntu_skeleton_preprocessing.py).

---

## 7. Summary of Missing Files & Structural Issues

1. **HMDB51 videos are unextracted:** All 51 classes in `datasets/HMDB51/hmdb51_org/` are still `.rar` archives.
2. **EMOTIC baseline model resources missing:** No pretrained weights or model architecture code found (`models/` is empty).
3. **EMOTIC inference notebook missing:** No `.ipynb` notebook found (`notebooks/` is empty).
4. **Root `requirements.txt` is a directory, not a file:** Remove/replace the empty directory with an actual `requirements.txt` file before installing Python dependencies.
5. **Double-nested EMOTIC folders & macOS artifacts:**
   - Images at `datasets/EMOTIC/emotic/emotic/` instead of `datasets/EMOTIC/emotic/` (contains 4 `.DS_Store` files).
   - Annotations at `datasets/EMOTIC/Annotations/Annotations/` instead of `datasets/EMOTIC/Annotations/` (sibling `__MACOSX/` folder with duplicate `._*` files).
6. **EMOTIC version mismatch to confirm:** Local `Annotations.mat` is CVPR 2017 MATLAB v5 format; confirm whether you also have/need the TPAMI preprocessed annotations.
7. **UCF101 split files missing:** `ucfTrainTestlist` (`classInd.txt`, `trainlist01..03.txt`, `testlist01..03.txt`) is not present (required for official reproducible benchmarks).
8. **NTU RGB+D metadata files missing:** No bundled action-name file or official 302-file missing-skeleton exclusion list (159 files < 500 B detected locally; empty sequences handled cleanly in `src/ntu_skeleton_preprocessing.py`).
9. **Local Python path note:** `python.exe` on `PATH` points to the Microsoft Store alias; Anaconda Python 3.14 is installed at `C:\Users\yesth\anaconda3\python.exe`. Use the Anaconda environment (or a dedicated conda env with Python 3.10–3.12 for PyTorch/MediaPipe wheel compatibility) when executing training/inference.
