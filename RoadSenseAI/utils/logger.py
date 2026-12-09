# utils/logger.py
import csv, logging, os
from datetime import datetime
from config import LOG_CSV_PATH, LOG_DIR, LOG_ENABLED

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
console_logger = logging.getLogger("RoadSenseAI")

CSV_HEADERS = ["timestamp","track_id","class_name","confidence",
               "distance","motion","severity","risk_score","risk_level","action"]

def _ensure_csv():
    os.makedirs(LOG_DIR, exist_ok=True)
    if not os.path.exists(LOG_CSV_PATH):
        with open(LOG_CSV_PATH, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_HEADERS).writeheader()

def log_detection(track_id, class_name, confidence, distance,
                  motion, severity, risk_score, risk_level, action):
    if not LOG_ENABLED:
        return
    _ensure_csv()
    row = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           "track_id": track_id, "class_name": class_name,
           "confidence": round(confidence, 3), "distance": distance,
           "motion": motion, "severity": severity, "risk_score": risk_score,
           "risk_level": risk_level, "action": action}
    try:
        with open(LOG_CSV_PATH, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_HEADERS).writerow(row)
    except Exception as e:
        console_logger.warning(f"CSV log write failed: {e}")

def info(msg):    console_logger.info(msg)
def warning(msg): console_logger.warning(msg)
def error(msg):   console_logger.error(msg)
