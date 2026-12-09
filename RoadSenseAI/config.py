# =============================================================
# config.py — Central Configuration for RoadSense AI
# =============================================================

import os

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best.pt")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
LOG_DIR    = os.path.join(OUTPUT_DIR, "logs")
VIDEO_DIR  = os.path.join(OUTPUT_DIR, "videos")
DATA_DIR   = os.path.join(BASE_DIR, "data")

# ── Class Names ───────────────────────────────────────────────
CLASS_NAMES = {
    0: "Pedestrian",
    1: "Vehicle",
    2: "Cyclist",
    3: "Pothole",
}

# ── Detection ─────────────────────────────────────────────────
DETECTION_CONF_THRESHOLD = 0.40
DETECTION_IOU_THRESHOLD  = 0.45
INPUT_IMAGE_SIZE         = 640

# ── Camera ────────────────────────────────────────────────────
DEFAULT_CAMERA_INDEX = 0
CAMERA_WIDTH         = 1280
CAMERA_HEIGHT        = 720
CAMERA_FPS           = 30

# ── Device: "auto" | "cpu" | "cuda" ──────────────────────────
DEVICE = "auto"

# ── Risk Weights (must sum to 1.0) ────────────────────────────
RISK_WEIGHTS = {
    "distance":    0.30,
    "object_type": 0.20,
    "motion":      0.20,
    "severity":    0.15,
    "position":    0.15,
}

# ── Object Base Risk ──────────────────────────────────────────
OBJECT_TYPE_RISK = {
    "Pedestrian": 1.00,
    "Cyclist":    0.85,
    "Vehicle":    0.70,
    "Pothole":    0.60,
}

# ── Distance Thresholds (fraction of frame height) ───────────
DISTANCE_THRESHOLDS = {
    "very_close": 0.55,
    "close":      0.35,
    "medium":     0.18,
}

# ── Risk Level Bands ──────────────────────────────────────────
RISK_LEVELS = {
    "Very Low":  (0,  20),
    "Low":       (21, 40),
    "Medium":    (41, 60),
    "High":      (61, 80),
    "Critical":  (81, 100),
}

# ── Decision Thresholds ───────────────────────────────────────
DECISION_THRESHOLDS = {
    "brake":       81,
    "slow_down":   61,
    "change_lane": 50,
    "maintain":    30,
}

# ── Logging ───────────────────────────────────────────────────
LOG_CSV_PATH = os.path.join(LOG_DIR, "risk_log.csv")
LOG_ENABLED  = True

# ── Visualization ─────────────────────────────────────────────
BBOX_THICKNESS   = 2
FONT_SCALE       = 0.55
RISK_HISTORY_LEN = 100

# ── Training ──────────────────────────────────────────────────
TRAIN_EPOCHS       = 100
TRAIN_BATCH        = 16
TRAIN_IMGSZ        = 640
TRAIN_LR0          = 0.001
TRAIN_OPTIMIZER    = "AdamW"
TRAIN_WORKERS      = 4
PRETRAINED_WEIGHTS = "yolo11m.pt"
