# ⚽ Football AI — Open-Source Tactical Analysis Pipeline

> A computer-vision pipeline that **trains a custom player detector**, **classifies teams using AI embeddings**, and **renders a real-time 2D tactical radar** — all from a standard broadcast football video.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![YOLO](https://img.shields.io/badge/Model-YOLO26m-red?logo=ultralytics)
![Platform](https://img.shields.io/badge/Platform-Google%20Colab%20T4-orange?logo=googlecolab)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

Built by [SportsFirst](https://sportsfirst.net) — a sports technology development studio

[Football AI Solutions](https://www.sportsfirst.net/sportai-1/football-ai) → · [Book a Call](https://calendly.com/sportsdev/product-consulting-meeting) · [sportsfirst.net](sportsfirst.net)

---

## 🎬 Demo Videos

### 🟦🩷 Phase 2 — Team Classification Output
> Players tracked with team-colored ellipses (Cyan = Team A · Pink = Team B) + persistent IDs

https://github.com/SportsFirstAI/football-analytics/raw/main/outputs/output_teams.mp4

---

### 📡 Phase 3 — Final Radar Pipeline (Split-Screen)
> Left: original broadcast frame with annotations · Right: real-time 2D tactical radar on a top-down pitch

https://github.com/SportsFirstAI/football-analytics/raw/main/outputs/final_bottom_radar.mp4

---

## 🧠 Pipeline Overview

```
Broadcast Video
      │
      ▼
┌──────────────────────────────────────┐
│  Notebook 01 · Object Detection      │  Custom YOLO26m trained on football dataset
│              + ByteTrack             │  4 classes: Ball · GK · Player · Referee
└──────────────────┬───────────────────┘
                   │
                   ▼
┌──────────────────────────────────────┐
│  Notebook 02 · Team Classification   │  889 jersey crops → SigLIP embeddings
│              via SigLIP + K-Means    │  K-Means (k=2) clusters into 2 teams
└──────────────────┬───────────────────┘
                   │
                   ▼
┌──────────────────────────────────────┐
│  Notebook 03 · Pitch Homography      │  Roboflow field detection (32 keypoints)
│              + 2D Radar              │  cv2.findHomography → player cm positions
│              + Split-Screen Export   │  ffmpeg H.264 pipe → final MP4
└──────────────────────────────────────┘
```

---

## 📁 Project Structure

```
football-ai/
│
├── Notebooks/
│   ├── 01_object_detection_and_tracking.ipynb   ← Train YOLO26m + run ByteTrack
│   ├── 02_team_clustering.ipynb                  ← SigLIP jersey embeddings + K-Means
│   └── 03_pitch_radar.ipynb                      ← Homography + radar + split-screen  ⬅ FINAL PIPELINE
│
├── outputs/                                       ← Demo output videos (committed to repo)
│   ├── output_teams.mp4                           ← Phase 2: team-colored tracking
│   └── final_bottom_radar.mp4                    ← Phase 3: camera + radar split-screen
│
├── datasets/                                      ← NOT in git (download below)
│   ├── football-players-detection.v20-rf-detr-m.yolo26.zip
│   ├── football-field-detection.v1i.yolov8.zip
│   └── ...
│
├── models/                                        ← NOT in git (download below)
│   ├── best-26m-30.pt       ← Best player detector weights (YOLO26m)
│   ├── best-pitch-100.pt    ← Pitch keypoint detector weights (YOLOv8x-pose)
│   └── player_crops.pkl     ← Saved SigLIP jersey crops for team clustering
│
├── test_video.mp4            ← NOT in git (raw broadcast clip — too large)
└── README.md
```

---

## 🗂️ Datasets

This project uses **two custom Roboflow datasets**. Download them via the Roboflow API.

### Dataset 1 — Football Players Detection (YOLO26m)

> Used in **Notebook 01** to train the player/ball/referee detector.

| Property | Value |
|---|---|
| Classes | Ball (0), Goalkeeper (1), Player (2), Referee (3) |
| Train images | 298 |
| Validation images | 49 |
| Format | YOLOv8 / YOLO26 |
| Source | [Roboflow Universe](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc) |

**Download (Python):**
```python
from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_API_KEY")  # get free key at roboflow.com
project = rf.workspace("roboflow-jvuqo").project("football-players-detection-3zvbc")
dataset = project.version(20).download("yolo26")
```

---

### Dataset 2 — Football Field / Pitch Keypoints (YOLOv8-Pose)

> Used in **Notebook 03** to detect 32 pitch landmark keypoints for homography.

| Property | Value |
|---|---|
| Keypoints per image | 32 pitch landmarks |
| Train images | 222 |
| Validation images | 30 |
| Format | YOLOv8 (pose) |
| Source | [Roboflow Universe](https://universe.roboflow.com/roboflow-jvuqo/football-field-detection-f07vi) |

**Download (Python):**
```python
from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("roboflow-jvuqo").project("football-field-detection-f07vi")
dataset = project.version(12).download("yolov8")
```

> **Free API key**: Sign up at [https://roboflow.com](https://roboflow.com) → Account Settings → Copy API Key

---

## 🚀 Getting Started

### Prerequisites

- Google Colab with **GPU enabled** (T4 or better) — [Open Colab](https://colab.research.google.com)
- A Roboflow account (free) for dataset downloads
- The 3 notebooks from this repo

### Step 1 — Clone the repo

```bash
git clone https://github.com/SportsFirstAI/football-analytics.git
cd football-analytics
```

### Step 2 — Get a test video

Any broadcast football clip works. The pipeline was developed on FIFA World Cup footage (~57 seconds, 1920×1080). Place it at the project root as `test_video.mp4`.

### Step 3 — Install dependencies

Run this in the first cell of each notebook, or install manually:

```bash
pip install ultralytics supervision transformers umap-learn scikit-learn
pip install git+https://github.com/roboflow/sports.git
pip install inference roboflow
```

### Step 4 — Run the notebooks in order

| # | Notebook | What it does | Output |
|---|---|---|---|
| 1 | `01_object_detection_and_tracking.ipynb` | Train YOLO26m + run ByteTrack | `outputs/output_tracked.mp4` |
| 2 | `02_team_clustering.ipynb` | SigLIP embeddings + K-Means team split | `outputs/output_teams.mp4` + `models/player_crops.pkl` |
| 3 | `03_pitch_radar.ipynb` | Homography + radar + split-screen export | `outputs/final_bottom_radar.mp4` |

> **⚡ Want to skip training?** Jump straight to Notebook 03 using the pre-trained weights. See [Using Pre-trained Weights](#-using-pre-trained-weights) below.

---

## 📓 Notebook 01 — Object Detection & Tracking

**File:** [`Notebooks/01_object_detection_and_tracking.ipynb`](Notebooks/01_object_detection_and_tracking.ipynb)

### What it does

1. **Installs** `ultralytics` and `supervision`
2. **Downloads** the football-players-detection dataset from Roboflow into `datasets/`
3. **Trains** a `YOLO26m` model from scratch:
   - `298` training images, `49` val images
   - `100 epochs`, `imgsz=1280`, `batch=6`
   - GPU: Tesla T4 (13–14 GB VRAM), ~2 hours total
   - Optimizer: AdamW auto-selected (`lr=0.00125`), AMP enabled
4. **Runs inference + ByteTrack** on the test video (first 300 frames):
   - Detects: Ball · GK · Player · Referee
   - Persistent player IDs via `sv.ByteTrack`
   - `EllipseAnnotator` + `LabelAnnotator` + `TriangleAnnotator` (ball)
5. **Saves** → `outputs/output_tracked.mp4`

### Key model stats

| Architecture | Parameters | GFLOPs | Train Images | Approx. mAP50 |
|---|---|---|---|---|
| YOLO26m (280 layers) | 21.8M | 74.7 | 298 | ~0.94 |

### Training command (inside notebook)

```python
from ultralytics import YOLO
model = YOLO("yolo26m.pt")
model.train(
    data="datasets/football-players-detection/data.yaml",
    epochs=100,
    imgsz=1280,
    batch=6,
    device=0,
    project="runs/detect",
    name="football_players"
)
```

---

## 📓 Notebook 02 — Team Classification

**File:** [`Notebooks/02_team_clustering.ipynb`](Notebooks/02_team_clustering.ipynb)

### What it does

1. **Installs** `ultralytics`, `supervision`, `transformers`, `umap-learn`, `scikit-learn`, `roboflow/sports`
2. **Collects player crops** — samples 1 frame/second (stride=30), crops detected players:
   - Collected **889 player crop images** across the full video
3. **Extracts SigLIP embeddings** — uses `google/siglip-base-patch16-224` to embed each jersey crop into a **768-dim** feature vector
4. **Trains K-Means (k=2)** — clusters embeddings into 2 team groups
5. **Runs the full inference pipeline** on 300 frames with team-colored annotations
6. **Saves** → `outputs/output_teams.mp4`

### Team classification flow

```
Jersey crop image
      ↓
  SigLIP encoder (vision-only, no text prompt needed)
      ↓
  768-dim embedding vector
      ↓
  K-Means clustering (k=2)
      ↓
  Team ID: 0 → Cyan #00F2FF  |  Team ID: 1 → Pink #FF1493
```

### Key snippet

```python
from sports.common.team import TeamClassifier

team_classifier = TeamClassifier(device="cuda")
team_classifier.fit(crops)  # 889 jersey crops
team_id = team_classifier.predict(crop)  # returns 0 or 1
```

---

## 📓 Notebook 03 — Pitch Homography & Radar *(Final Pipeline)*

**File:** [`Notebooks/03_pitch_radar.ipynb`](Notebooks/03_pitch_radar.ipynb)

This is the **master notebook** that combines everything into the final split-screen radar video.

### What it does — step by step

#### 1. Pitch Drawing
Renders a complete top-down football pitch using `SoccerPitchConfiguration` (12000×7000 cm):
- Outer boundary, halfway line, centre circle + spot
- Penalty boxes + goal boxes, penalty spots + D-arcs, corner arcs
- Alternating grass stripe effect

#### 2. Pitch Keypoint Detection
Uses `FIELD_DETECTION_MODEL` (YOLOv8x-pose trained on Roboflow) every 10 frames:
- Detects **32 pitch landmark keypoints** per frame
- Filters by `confidence > 0.5`, requires ≥ 6 good points
- Validates homography quality (rejects if > 30% outliers)

#### 3. Homography Estimation
Builds a perspective transform from camera view → pitch coordinates:
- `cv2.findHomography` via `ViewTransformer`
- Maps camera pixel coords → pitch cm coordinates
- `FLIP_X` / `FLIP_Y` toggles to correct axis mirroring

#### 4. Player Tracking + Team Classification
Same pipeline as Notebook 02 — YOLO26m → ByteTrack → SigLIP → K-Means

#### 5. Radar Rendering (per frame)
- Transforms player foot positions to pitch coords
- Outlier rejection (±25% outside pitch bounds)
- **EMA smoothing** (`ALPHA=0.5`) for stable dot positions
- Team-colored dots with white border

#### 6. Split-Screen Stitching
Camera frame (left) + separator + scaled radar (right) → single frame

#### 7. Video Export
Raw BGR frames piped directly into `ffmpeg` stdin → H.264 MP4 (avoids mp4v codec failures on Linux/Colab)

### Tunable parameters

```python
# In Notebook 03 — tweak these for your video:
FLIP_X       = True   # Flip radar X-axis if players mirror left↔right
FLIP_Y       = False  # Flip radar Y-axis if players mirror top↔bottom
ALPHA        = 0.5    # EMA smoothing: 0.1=very smooth · 1.0=no smoothing
DEBUG_FRAME  = True   # Draws projected pitch corners on first 5 frames
```

### Output

```
✅ Done! 300 frames → final_bottom_radar.mp4 (~54 MB)
   Processed in ~1 min 46 sec on Tesla T4
```

---

## ⬇️ Using Pre-trained Weights

If you want to **skip training** and run inference directly, follow these steps.

### Model weights

The `.pt` files are too large for git. Two options:

**Option A — Retrain from scratch** (recommended, takes ~2.5 h on T4)
- Run Notebook 01 to train the player detector → saves `best-26m-30.pt`
- Run Notebook 03 Cell 0 to train the pitch detector → saves `best-pitch-100.pt`

**Option B — Ask the maintainer for a Google Drive link**

### Load weights in Notebook 03

```python
from ultralytics import YOLO

# Player detector (trained in Notebook 01)
PLAYER_DETECTION_MODEL = YOLO("models/best-26m-30.pt")

# Pitch keypoint detector (trained in Notebook 03, Cell 0)
FIELD_DETECTION_MODEL  = YOLO("models/best-pitch-100.pt")
```

### Load saved player crops (skip re-embedding in Notebook 03)

```python
import pickle

with open("models/player_crops.pkl", "rb") as f:
    player_crops = pickle.load(f)

from sports.common.team import TeamClassifier
team_classifier = TeamClassifier(device="cuda")
team_classifier.fit(player_crops)  # instant — no GPU needed for fit step
```

---

## ⚙️ Tech Stack

| Component | Library / Tool |
|---|---|
| Object Detection | [Ultralytics YOLO26m](https://github.com/ultralytics/ultralytics) |
| Multi-Object Tracking | [Supervision ByteTrack](https://github.com/roboflow/supervision) |
| Vision Embeddings | [Google SigLIP](https://huggingface.co/google/siglip-base-patch16-224) |
| Team Clustering | [Roboflow Sports — TeamClassifier](https://github.com/roboflow/sports) |
| Pitch Config | [Roboflow Sports — SoccerPitchConfiguration](https://github.com/roboflow/sports) |
| Homography | OpenCV `cv2.findHomography` via `ViewTransformer` |
| Pitch Keypoints | YOLOv8x-pose trained on Roboflow field dataset |
| Video Export | ffmpeg stdin pipe (`libx264`) |
| Image Processing | OpenCV, NumPy |
| Platform | Google Colab (Tesla T4 GPU) |

---

## 🗺️ Roadmap

- [ ] Ball tracking dot on the radar
- [ ] Possession % stats overlay
- [ ] Player speed & distance metrics
- [ ] Formation detection (4-3-3, 4-4-2, etc.)
- [ ] Full-match processing (beyond 300 frames)
- [ ] Streamlit / Gradio web demo

---

🏢 About SportsFirst

This project is built and maintained by [SportsFirst](https://www.sportsfirst.net/), a custom sports technology development studio. Since 2014, we've designed, built, and scaled sports products for NFL teams, Stack Sports, USA Rugby, Super Rugby, Svexa, and 25+ sports startups — across sports AI, video analysis, coaching tools, fan engagement, and ticketing.

Building a baseball AI or sports video analysis product? We help sports startups, academies, and organizations go from idea to production — AI pipelines, mobile apps, backend, and scaling.


⚽ [Football AI Solutions for Smarter Game Analysis](https://www.sportsfirst.net/sportai-1/football-ai)
⚽ [AI Scout Football Platform for Smarter Player Scouting](https://www.sportsfirst.net/sportai-1/ai-scout-football-platform-for-smarter-player-scouting-)
⚽ [Ball Tracking AI for Sports Video Analysis](https://www.sportsfirst.net/sportai-1/-ball-tracking-ai-for-sports-video-analysis-)
🤖 [AI Solutions by Sport — Full Directory](https://www.sportsfirst.net/sportai-1)
📱 [Sports App Development](https://www.sportsfirst.net/sportsappdevelopmentcompany)
📅 [Book a call with our team](https://calendly.com/sportsdev) or [contact us](https://www.sportsfirst.net/contact)


## 📄 License

MIT — free to use, modify, and distribute.

---

## 🙏 Credits

- [Roboflow Universe](https://universe.roboflow.com) — datasets and inference SDK
- [Ultralytics](https://github.com/ultralytics/ultralytics) — YOLO model family
- [Supervision](https://github.com/roboflow/supervision) — tracking & annotation utilities
- [Roboflow Sports](https://github.com/roboflow/sports) — `TeamClassifier` and `SoccerPitchConfiguration`
- [Google SigLIP](https://huggingface.co/google/siglip-base-patch16-224) — vision embeddings for jersey classification
