# ⚽ Football AI — Tactical Analysis Pipeline

A computer vision pipeline that trains a custom player detector, classifies teams using AI embeddings, and renders a real-time 2D tactical radar — all from a standard broadcast football video.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![YOLO](https://img.shields.io/badge/Model-YOLO26m-red)
![Colab](https://img.shields.io/badge/Platform-Google%20Colab%20T4-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 🎬 What It Produces

A side-by-side split-screen video:

| Left Panel | Right Panel |
|---|---|
| Original broadcast frame with tracked player ellipses + ID labels | Top-down 2D tactical radar with team-colored dots on a fully drawn football pitch |

---

## 🧠 Pipeline Overview

```
Broadcast Video
      │
      ▼
┌──────────────────────────────┐
│ 01 · Object Detection        │  Custom YOLO26m trained on football dataset
│     + ByteTrack              │  4 classes: Ball, GK, Player, Referee
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐
│ 02 · Team Classification     │  889 jersey crops → SigLIP embeddings
│     via SigLIP + K-Means     │  K-Means (k=2) clusters into 2 teams
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐
│ 03 · Pitch Homography        │  Roboflow field detection → pitch keypoints
│     + 2D Radar               │  cv2.findHomography → player cm positions
│     + Split-Screen Export    │  ffmpeg H.264 pipe → final MP4
└──────────────────────────────┘
```

---

## 📁 Project Structure

```
football-ai/
│
├── Notebooks/
│   ├── 01_object_detection_and_tracking.ipynb   ← Train YOLO26m + run ByteTrack
│   ├── 02_team_clustering.ipynb                  ← SigLIP jersey embeddings + K-Means
│   └── 03_pitch_radar.ipynb                      ← Homography + radar + split-screen video
│
├── datasets/
│   ├── football-players-detection.v20-rf-detr-m.yolo26.zip  ← Player detection dataset
│   ├── football-field-detection.v1i.yolov8.zip               ← Pitch keypoint dataset
│   ├── object_datasets.zip                                    ← Additional object data
│   └── pitch_dataset.zip                                      ← Additional pitch data
│
├── models/
│   ├── best-26m-30.pt       ← Best player detection weights (epoch 30, YOLO26m)
│   ├── best-26m-28.pt       ← Previous checkpoint (epoch 28)
│   ├── best-pitch-100.pt    ← Pitch keypoint detection weights (epoch 100)
│   └── player_crops.pkl     ← Saved player crops for team clustering
│
├── outputs/
│   ├── output_tracked.mp4         ← Phase 1 output: tracked video with class labels
│   ├── output_teams.mp4           ← Phase 2 output: team-colored annotations
│   ├── final_split_screen.mp4     ← Phase 3 output: camera + radar split-screen
│   ├── final_split_screen1.mp4    ← Iteration 1 of radar output
│   └── final_split_screen2.mp4    ← Iteration 2 of radar output
│
├── test_video.mp4    ← Input broadcast clip (~57 seconds, FIFA World Cup footage)
└── README.md
```

---

## 📓 Notebook 01 — Object Detection & Tracking

**File:** [`Notebooks/01_object_detection_and_tracking.ipynb`](Notebooks/01_object_detection_and_tracking.ipynb)

### What it does
1. **Installs** `ultralytics` and `supervision`
2. **Extracts** the football-players-detection dataset from zip into `/datasets/`
3. **Trains** a `YOLO26m` model from scratch on the custom dataset:
   - `298` training images, `49` validation images
   - `100 epochs`, `imgsz=1280`, `batch=6`
   - GPU: Tesla T4 (13–14 GB VRAM)
   - Optimizer: AdamW auto-selected (`lr=0.00125`)
   - AMP (Automatic Mixed Precision) enabled
4. **Runs inference + ByteTrack** on `test_video.mp4` (first 300 frames):
   - Detects: Ball (0), GK (1), Player (2), Referee (3)
   - Tracks all humans with persistent IDs via `sv.ByteTrack`
   - Annotates with `EllipseAnnotator` + `LabelAnnotator` + `TriangleAnnotator` (ball)
5. **Saves** annotated video → `outputs/output_tracked.mp4`

### Key model stats (YOLO26m)
| Architecture | Parameters | GFLOPs | Training Images |
|---|---|---|---|
| YOLO26m (280 layers) | 21.8M | 74.7 | 298 |

---

## 📓 Notebook 02 — Team Classification

**File:** [`Notebooks/02_team_clustering.ipynb`](Notebooks/02_team_clustering.ipynb)

### What it does
1. **Installs** `ultralytics`, `supervision`, `transformers`, `umap-learn`, `scikit-learn`, `roboflow/sports`
2. **Collects player crops** — samples 1 frame/second (stride=30), crops all detected players:
   - Collected **889 player crop images** across the full video
3. **Extracts SigLIP embeddings** — uses `google/siglip-base-patch16-224` to embed each jersey crop into a 768-dim feature vector
4. **Trains K-Means (k=2)** — clusters embeddings into 2 team groups via `TeamClassifier`
5. **Runs the full inference pipeline** on 300 frames:
   - YOLO26m detection → ByteTrack → per-frame team prediction
   - `EllipseAnnotator` with 2-color team palette (Cyan `#00F2FF` / Pink `#FF1493`)
   - `LabelAnnotator` with tracker ID labels
   - Ball marked with `TriangleAnnotator` (lime green)
6. **Saves** → `outputs/output_teams.mp4`

### Team classification approach
```
Jersey crop image
      ↓
  SigLIP encoder (vision-only, no text)
      ↓
  768-dim embedding
      ↓
  K-Means clustering (k=2)
      ↓
  Team ID: 0 (Cyan) or 1 (Pink)
```

---

## 📓 Notebook 03 — Pitch Homography & Radar

**File:** [`Notebooks/03_pitch_radar.ipynb`](Notebooks/03_pitch_radar.ipynb)

### What it does
This notebook is the full master pipeline combining everything into a split-screen radar video.

#### Step-by-step
1. **Pitch drawing** — draws a complete top-down football pitch using `SoccerPitchConfiguration` (12000×7000 cm):
   - Outer boundary, halfway line
   - Centre circle + centre spot
   - Left & right penalty boxes + goal boxes
   - Penalty spots + D-arcs
   - Corner arcs
   - Alternating grass stripe effect

2. **Pitch keypoint detection** — uses `FIELD_DETECTION_MODEL` (Roboflow inference) every 10 frames:
   - Detects 32 pitch landmark keypoints per frame
   - Filters by confidence > 0.5, requires ≥ 6 good points
   - Validates homography quality (rejects if >30% outliers)

3. **Homography estimation** — builds a perspective transform:
   - `cv2.findHomography` via `ViewTransformer`
   - Maps camera pixel coords → pitch cm coordinates
   - `FLIP_X` / `FLIP_Y` toggles to correct axis mirroring

4. **Player tracking + team classification** (same as Notebook 02)

5. **Radar rendering** per frame:
   - Transforms player foot positions to pitch coords
   - Applies outlier rejection (±25% outside pitch bounds)
   - EMA smoothing (`ALPHA=0.5`) for stable positions
   - Draws team-colored dots with white border

6. **Split-screen stitching** — camera frame + separator + scaled radar

7. **Video export** — pipes raw BGR frames directly into `ffmpeg` stdin → H.264 MP4:
   - Avoids `mp4v` codec failures on Linux/Colab
   - Output: 300 frames, ~3.8 MB, `final_split_screen.mp4`

### Output (300 frames processed in ~1 min 46 sec on T4)
```
✅ Done! 300 frames → final_split_screen.mp4 (3.8 MB)
```

---

## ⚙️ Tech Stack

| Component | Library |
|---|---|
| Object Detection | [Ultralytics YOLO26m](https://github.com/ultralytics/ultralytics) |
| Multi-Object Tracking | [Supervision ByteTrack](https://github.com/roboflow/supervision) |
| Vision Embeddings | [Google SigLIP](https://huggingface.co/google/siglip-base-patch16-224) |
| Team Clustering | [Roboflow Sports — TeamClassifier](https://github.com/roboflow/sports) |
| Pitch Config | [Roboflow Sports — SoccerPitchConfiguration](https://github.com/roboflow/sports) |
| Homography | OpenCV `cv2.findHomography` via `ViewTransformer` |
| Pitch Keypoints | Roboflow Inference Server |
| Video Export | ffmpeg stdin pipe (`libx264`) |
| Image Processing | OpenCV, NumPy |
| Platform | Google Colab (Tesla T4 GPU) |

---

## 🚀 Getting Started

### 1. Install dependencies
```bash
pip install ultralytics supervision transformers umap-learn scikit-learn
pip install git+https://github.com/roboflow/sports.git
pip install inference
```

### 2. Run on Colab (GPU required)

| Step | Notebook | Output |
|---|---|---|
| 1 | `01_object_detection_and_tracking.ipynb` | `outputs/output_tracked.mp4` |
| 2 | `02_team_clustering.ipynb` | `outputs/output_teams.mp4` + `models/player_crops.pkl` |
| 3 | `03_pitch_radar.ipynb` | `outputs/final_split_screen.mp4` |

### 3. Radar tuning parameters (Notebook 03)
```python
FLIP_X = True    # Flip radar X-axis if players appear mirrored left↔right
FLIP_Y = False   # Flip radar Y-axis if players appear mirrored top↔bottom
ALPHA  = 0.5     # EMA smoothing: 0.1=very smooth, 1.0=instant (no smoothing)
DEBUG_FRAME = True  # Draws projected pitch corners on first 5 frames for calibration check
```

---

## 🗺️ Roadmap

- [ ] Ball tracking dot on the radar
- [ ] Possession % stats overlay
- [ ] Player speed & distance metrics
- [ ] Formation detection (4-3-3, 4-4-2, etc.)
- [ ] Full-match processing (beyond 300 frames)
- [ ] Streamlit / Gradio web demo

---

## 📄 License

MIT — free to use, modify, and distribute.