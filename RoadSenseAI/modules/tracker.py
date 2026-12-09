# modules/tracker.py
import os
import numpy as np
import torch
from ultralytics import YOLO
from config import (DETECTION_CONF_THRESHOLD, DETECTION_IOU_THRESHOLD,
                    INPUT_IMAGE_SIZE, DEVICE)
from utils.logger import info, warning

# COCO class id → RoadSenseAI class name
_COCO_REMAP = {
    0:  "Pedestrian",   # person
    1:  "Cyclist",      # bicycle
    2:  "Vehicle",      # car
    3:  "Vehicle",      # motorcycle  (shown as Vehicle for risk scoring)
    5:  "Vehicle",      # bus
    6:  "Vehicle",      # train
    7:  "Vehicle",      # truck
}
_ALLOWED = set(_COCO_REMAP.keys())

def _resolve_device():
    if DEVICE == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return DEVICE

def _load_detector():
    """Use yolov8n (COCO) for reliable real-world detection."""
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pt   = os.path.join(base, "yolov8n.pt")
    model = YOLO(pt)
    model.to(_resolve_device())
    info("Detector loaded: yolov8n (COCO)")
    return model

class ByteTracker:
    """Wraps Ultralytics ByteTrack integration."""

    def __init__(self, model: YOLO = None):
        self._model  = _load_detector()          # always use yolov8n
        self._device = _resolve_device()
        self.track_history: dict = {}
        info("ByteTracker initialised.")

    def update(self, frame: np.ndarray) -> list:
        try:
            results = self._model.track(
                source=frame, conf=0.30,
                iou=DETECTION_IOU_THRESHOLD, imgsz=INPUT_IMAGE_SIZE,
                tracker="bytetrack.yaml", persist=True,
                device=self._device, verbose=False,
                classes=list(_ALLOWED))
        except Exception as exc:
            warning(f"Tracker error: {exc}")
            return []

        tracked = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                class_id = int(box.cls[0])
                if class_id not in _ALLOWED:
                    continue
                x1,y1,x2,y2 = box.xyxy[0].tolist()
                conf       = float(box.conf[0])
                track_id   = int(box.id[0]) if box.id is not None else -1
                class_name = _COCO_REMAP[class_id]
                cx = (x1+x2)/2; cy = (y1+y2)/2
                history = self.track_history.setdefault(track_id, [])
                prev_center = history[-1] if history else (cx, cy)
                history.append((cx, cy))
                if len(history) > 30:
                    history.pop(0)
                tracked.append({"x1":x1,"y1":y1,"x2":x2,"y2":y2,
                                 "confidence":conf,"class_id":class_id,
                                 "class_name":class_name,"track_id":track_id,
                                 "prev_center":prev_center,"curr_center":(cx,cy)})
        return tracked

    def reset(self):
        self.track_history.clear()
