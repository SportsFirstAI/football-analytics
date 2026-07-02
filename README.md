# ⚽ Football AI — Tactical Analysis Pipeline

A computer vision pipeline that detects players, classifies them by team using AI embeddings, and renders a real-time 2D tactical radar — all from a standard broadcast football video.

![Pipeline Output](https://img.shields.io/badge/Output-Split--Screen%20MP4-brightgreen) ![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![YOLO](https://img.shields.io/badge/Model-YOLOv8-red) ![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📽️ What It Produces

A side-by-side split-screen video:

| Left Panel | Right Panel |
|---|---|
| Original broadcast frame with player ellipses + tracker ID labels | Top-down 2D tactical radar with color-coded team dots on a drawn football pitch |

---

## 🧠 How It Works — Pipeline Overview

```
Broadcast Video
      │
      ▼
┌─────────────────────────┐
│  1. Player Detection    │  YOLOv8 custom model (best-26m-30.pt)
│     (class_id == 2)     │  imgsz=1280, conf=0.3
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  2. Multi-Object        │  supervision ByteTrack
│     Tracking            │  Assigns stable tracker IDs
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  3. Team Classification │  SigLIP vision encoder (Google)
│     (K-Means, k=2)      │  Embeds jersey crops → K-Means clusters
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  4. Pitch Keypoint      │  Roboflow Inference field detection model
│     Detection           │  Detects pitch landmarks every 10 frames
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  5. Homography          │  ViewTransformer (cv2.findHomography)
│     Estimation          │  Maps camera pixels → pitch cm coordinates
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  6. 2D Radar Rendering  │  Drawn pitch + colored player dots
│     + EMA Smoothing     │  Exponential moving average on positions
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  7. Video Export        │  ffmpeg pipe → H.264 MP4
│     (split-screen)      │  Reliable output, no codec issues
└─────────────────────────┘
```

---

## 📁 Project Structure

```
football-ai/
├── Notebooks/
│   ├── 01_object_detection_and_tracking.ipynb   # Phase 1: Detection & tracking
│   └── 02_team_clustering.ipynb                  # Phase 2: Team classification + radar
│
├── best-26m-30.pt       # Custom YOLOv8 player detection weights
├── best-26m-28.pt       # Previous checkpoint
├── best-26m-22.pt       # Earlier checkpoint
├── best-26n-50.pt       # YOLOv8n variant checkpoint
├── best-pitch-100.pt    # Pitch keypoint detection weights
│
├── test_video.mp4       # Input broadcast clip (~57s)
└── final_split_screen.mp4  # Output: radar + camera split-screen
```

---

## 🔬 Phase 1 — Object Detection & Tracking

**Notebook:** `01_object_detection_and_tracking.ipynb`

### What was built
- Trained/fine-tuned a **YOLOv8-26M** model on a custom football dataset with classes:
  - `0` — Ball
  - `1` — Goalkeeper  
  - `2` — Player
  - `3` — Referee
- Integrated **supervision ByteTrack** for stable multi-object tracking with persistent IDs across frames
- Applied **NMS** (threshold=0.5) to reduce duplicate detections
- Annotated video with:
  - `EllipseAnnotator` — team-colored ellipse under each player's feet
  - `LabelAnnotator` — tracker ID label above each player
  - `TriangleAnnotator` — lime-colored marker on the ball

### Output
- `output_tracked.mp4` — tracked video with all annotations

---

## 🎨 Phase 2 — Team Classification + 2D Radar

**Notebook:** `02_team_clustering.ipynb`

### Step 1: Collect Jersey Crops
- Sampled 1 frame per second from the video (stride=30)
- Cropped bounding box regions of all detected players
- Collected **889 player crops** for training

### Step 2: Team Clustering with SigLIP
- Used **Google SigLIP** (`google/siglip-base-patch16-224`) as a vision encoder
- Extracted 768-dim embeddings for each jersey crop
- Ran **K-Means (k=2)** to cluster into 2 team groups
- Result: `TeamClassifier` that predicts `0` (cyan) or `1` (pink) for any player crop

### Step 3: 2D Radar Rendering
- Drew a complete top-down football pitch using `SoccerPitchConfiguration`:
  - Outer boundary, halfway line
  - Centre circle + centre spot
  - Left & right penalty boxes
  - Left & right goal boxes
  - Penalty spots + D-arcs
  - Corner arcs
- Used a **Roboflow field detection model** to detect pitch keypoint landmarks per frame
- Built a **homography matrix** (`cv2.findHomography`) mapping camera pixels → pitch coordinates (cm)
- Applied **Exponential Moving Average (EMA)** smoothing on player positions for stability
- Added **outlier rejection** — skips any player projected >25% outside pitch bounds
- Added **homography validation** — rejects unreliable calibrations (>30% keypoint outliers)

### Step 4: Split-Screen Video Export
- Stitched camera frame (left) + radar (right) side by side
- Exported via **direct ffmpeg stdin pipe** → H.264 MP4 (avoids `mp4v` codec failures on Linux/Colab)

---

## ⚙️ Tech Stack

| Component | Library / Tool |
|---|---|
| Object Detection | [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) |
| Multi-Object Tracking | [Supervision ByteTrack](https://github.com/roboflow/supervision) |
| Vision Embeddings | [Google SigLIP (HuggingFace)](https://huggingface.co/google/siglip-base-patch16-224) |
| Team Clustering | [Roboflow Sports](https://github.com/roboflow/sports) — `TeamClassifier` |
| Pitch Config | [Roboflow Sports](https://github.com/roboflow/sports) — `SoccerPitchConfiguration` |
| Homography | OpenCV `cv2.findHomography` via `ViewTransformer` |
| Pitch Keypoints | Roboflow Inference — field detection model |
| Video I/O | supervision `VideoSink` / ffmpeg pipe |
| Image Processing | OpenCV, NumPy |

---

## 🚀 Getting Started

### Requirements
```bash
pip install ultralytics supervision transformers umap-learn scikit-learn
pip install git+https://github.com/roboflow/sports.git
pip install inference  # Roboflow inference server
```

### Running on Colab (recommended — needs GPU)

1. Upload `test_video.mp4` and your model weights to `/content/`
2. Run **Cell 1** — install dependencies
3. Run **Cell 2** — collect player crops & train team classifier
4. Run **Cell 3** — master radar pipeline → downloads `final_split_screen.mp4`

### Tuning Parameters (Cell 3)

```python
FLIP_X = True    # Flip radar X-axis if players appear mirrored left↔right
FLIP_Y = False   # Flip radar Y-axis if players appear mirrored top↔bottom  
ALPHA  = 0.5     # EMA smoothing: 0.1=very smooth, 1.0=instant response
MAX_REPROJ_ERROR = 50   # Homography quality threshold (pixels)
DEBUG_FRAME = True      # Overlay pitch corner projections on first 5 frames
```

---

## 🐛 Known Issues & Fixes Applied

| Issue | Root Cause | Fix |
|---|---|---|
| 258-byte empty video | `mp4v` codec fails silently on Colab/Linux | ffmpeg stdin pipe with `libx264` |
| AVI output instead of MP4 | `os.system('ffmpeg ...')` ran after sink closed | Direct `subprocess.Popen` pipe |
| Pitch lines didn't match player dots | Axes swapped: x divided by `width` instead of `length` | Consistent `x/CONFIG.length`, `y/CONFIG.width` |
| No center circle / D-arcs on pitch | `CONFIG.edges` only has straight line segments | Custom `draw_pitch()` function with all markings |
| Players mirrored on radar | Keypoint model origin maps to opposite end of camera view | `FLIP_X = True` toggle |
| Laggy player positions | EMA `ALPHA=0.2` too slow, update every 30 frames | Raised to `ALPHA=0.5`, update every 10 frames |
| Outlier positions bleeding via smoothing | EMA applied before outlier rejection | Outlier check runs before EMA |
| Stale bad homographies | No validation of homography quality | Reprojection error check; reject if >30% outliers |
| Double YOLO inference per frame | `sv.Detections.from_ultralytics()` called twice | Saved to `all_det`, filtered once |

---

## 📊 Model Info

| Model | Architecture | Dataset | Classes | mAP |
|---|---|---|---|---|
| `best-26m-30.pt` | YOLOv8-26M | Custom football dataset | Ball, GK, Player, Referee | — |
| `best-pitch-100.pt` | YOLOv8-pose | Pitch keypoint dataset | 32 pitch landmarks | — |

---

## 🗺️ Roadmap / What's Next

- [ ] Ball tracking on the radar (separate dot)
- [ ] Possession stats overlay (% time each team holds ball)
- [ ] Speed / distance metrics per player
- [ ] Formation detection (4-3-3, 4-4-2, etc.)
- [ ] Full-match processing (not just 300 frames)
- [ ] Streamlit or Gradio web demo

---

## 📄 License

MIT License — free to use, modify, and distribute.