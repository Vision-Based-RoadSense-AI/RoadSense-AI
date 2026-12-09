# 🚗 RoadSense AI
## Vision-Based Multi-Hazard Risk Assessment & Driving Decision Support System

---

## Problem Statement
Road accidents remain a leading cause of fatalities worldwide. Drivers often fail to perceive multiple simultaneous hazards — pedestrians, vehicles, cyclists, and potholes — in time to react safely. This project builds a real-time RGB-camera-based intelligent driver assistance system that detects, tracks, scores, and prioritises road hazards and recommends safe driving actions.

## Research Gap
Existing ADAS systems rely on expensive LiDAR, radar, or stereo cameras. This project demonstrates that a single low-cost RGB dashboard camera combined with deep learning can provide meaningful multi-hazard risk assessment and decision support.

## Objectives
1. Detect pedestrians, vehicles, cyclists, and potholes using YOLOv11.
2. Track objects persistently using ByteTrack.
3. Estimate relative distance and motion from bounding-box geometry.
4. Score every hazard using a configurable weighted risk formula.
5. Prioritise hazards and recommend a driving action in real time.
6. Display all results in a live Streamlit dashboard.

---

## System Architecture

```
RGB Camera / Video
       ↓
OpenCV Frame Capture
       ↓
YOLOv11 Detection
       ↓
ByteTrack Tracking
       ↓
Distance Estimation
       ↓
Motion Estimation
       ↓
Pothole Severity
       ↓
Risk Scoring Engine
       ↓
Hazard Prioritisation
       ↓
Decision Support Engine
       ↓
Streamlit Dashboard
```

---

## Technology Stack
| Component | Technology |
|-----------|-----------|
| Language | Python 3.12+ |
| Detection | Ultralytics YOLOv11 |
| Tracking | ByteTrack (via Ultralytics) |
| Vision | OpenCV |
| Dashboard | Streamlit |
| Deep Learning | PyTorch |
| Data | NumPy, Pandas |
| Visualisation | Matplotlib, Plotly |

---

## Project Structure
```
RoadSenseAI/
├── app.py                    ← Streamlit dashboard (main entry point)
├── config.py                 ← All configuration
├── requirements.txt
├── README.md
├── models/
│   └── best.pt               ← Place trained model here
├── modules/
│   ├── camera_manager.py     ← Webcam / USB camera access
│   ├── detector.py           ← YOLOv11 inference
│   ├── tracker.py            ← ByteTrack integration
│   ├── distance_estimator.py ← Relative distance
│   ├── motion_estimator.py   ← Motion classification
│   ├── pothole_severity.py   ← Pothole severity
│   ├── position_analyzer.py  ← Horizontal position
│   ├── risk_engine.py        ← Weighted risk scoring
│   ├── decision_engine.py    ← Rule-based action recommendation
│   └── pipeline.py           ← Full frame processing pipeline
├── utils/
│   ├── visualization.py      ← Frame annotation
│   ├── fps_counter.py        ← Real FPS measurement
│   └── logger.py             ← CSV + console logging
├── training/
│   ├── train.py              ← YOLOv11 training script
│   ├── evaluate.py           ← Evaluation + scenario tests
│   └── dataset.yaml          ← Dataset configuration
├── data/
│   ├── sample_videos/
│   └── test_images/
└── outputs/
    ├── videos/
    └── logs/
        └── risk_log.csv
```

---

## Installation

### 1. Python Environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux/Mac
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. GPU / CUDA (optional but recommended)
Install PyTorch with CUDA from https://pytorch.org/get-started/locally/
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

---

## Dataset Preparation

### Sources
| Class | Datasets |
|-------|---------|
| Pedestrian | COCO 2017, BDD100K |
| Vehicle | COCO 2017, KITTI, BDD100K |
| Cyclist | KITTI, BDD100K |
| Pothole | RDD2022, Roboflow Pothole Dataset |

### Download Links
- COCO 2017: https://cocodataset.org/#download
- BDD100K: https://bdd-data.berkeley.edu/
- KITTI: https://www.cvlibs.net/datasets/kitti/
- RDD2022: https://github.com/sekilab/RoadDamageDetector
- Roboflow Pothole: https://universe.roboflow.com/search?q=pothole

### Dataset Structure
```
dataset/
├── images/
│   ├── train/   ← training images (.jpg/.png)
│   ├── val/     ← validation images
│   └── test/    ← test images
└── labels/
    ├── train/   ← YOLO format .txt files
    ├── val/
    └── test/
```

### YOLO Label Format
```
<class_id> <cx> <cy> <width> <height>
```
All values normalised 0–1. One file per image, same name.

---

## Model Training

```bash
python training/train.py \
    --data training/dataset.yaml \
    --epochs 100 \
    --batch 16 \
    --imgsz 640 \
    --device 0
```

After training, `best.pt` is automatically copied to `models/best.pt`.

---

## Running the Application

```bash
streamlit run app.py
```

Open browser at: http://localhost:8501

---

## Using Live Camera
1. Select **Live Camera** in the sidebar.
2. Choose camera index (0 = built-in, 1/2 = USB).
3. Click **▶ Start**.
4. The live feed processes through the full pipeline.
5. Click **⏹ Stop** to stop.

## Using Uploaded Video
1. Select **Upload Video** in the sidebar.
2. Upload an MP4/AVI/MOV/MKV file.
3. Click **▶ Process Video**.

---

## Evaluation

```bash
# Run scenario tests only (no model needed)
python training/evaluate.py --skip-model

# Full evaluation with trained model
python training/evaluate.py --model models/best.pt --data training/dataset.yaml
```

---

## Limitations
1. Uses RGB camera only — no LiDAR, radar, or thermal.
2. Distance estimation is approximate (bounding-box based).
3. Pothole severity is an image-based visual estimate.
4. Decision support is rule-based, not learned.
5. Designed for daytime/normal lighting conditions.
6. **Does NOT control the vehicle. Driver retains full control.**
7. Not a certified automotive safety system.

---

## Future Enhancements
- Monocular depth estimation (MiDaS / DepthAnything)
- Night-time / adverse weather adaptation
- Lane detection integration
- Speed estimation via optical flow
- Multi-camera fusion
- Edge deployment (Jetson Nano / Raspberry Pi)
- ONNX / TensorRT export for faster inference

---

## Risk Score Formula
```
Risk = 0.30 × Distance_Score
     + 0.20 × ObjectType_Score
     + 0.20 × Motion_Score
     + 0.15 × Severity_Score
     + 0.15 × Position_Score

Normalised to 0–100
```

| Score | Level |
|-------|-------|
| 0–20 | Very Low |
| 21–40 | Low |
| 41–60 | Medium |
| 61–80 | High |
| 81–100 | Critical |

---

## Decision Rules
| Condition | Action |
|-----------|--------|
| Risk ≥ 81 | Brake Immediately |
| High-risk pedestrian approaching center | Brake Immediately |
| Risk ≥ 61, center, side clear | Change Lane |
| Risk ≥ 61 | Slow Down |
| Risk ≥ 50, center | Slow Down |
| Risk ≥ 30 | Maintain Lane |
| Risk < 30 | Proceed |
