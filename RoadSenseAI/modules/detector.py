# modules/detector.py
import os
import numpy as np
import torch
from ultralytics import YOLO
from config import (MODEL_PATH, DETECTION_CONF_THRESHOLD, DETECTION_IOU_THRESHOLD,
                    INPUT_IMAGE_SIZE, CLASS_NAMES, DEVICE, PRETRAINED_WEIGHTS)
from utils.logger import info, warning, error

def _resolve_device(d):
    if d == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if d == "cuda" and not torch.cuda.is_available():
        warning("CUDA not available, using CPU.")
        return "cpu"
    return d

class Detector:
    """YOLOv11 single-frame inference wrapper."""

    def __init__(self):
        self.device = _resolve_device(DEVICE)
        self.model  = self._load_model()
        info(f"Detector ready on {self.device.upper()}")

    def _load_model(self):
        if os.path.exists(MODEL_PATH):
            info(f"Loading custom model: {MODEL_PATH}")
            model = YOLO(MODEL_PATH)
        else:
            warning(f"Custom model not found. Loading pretrained {PRETRAINED_WEIGHTS}.")
            model = YOLO(PRETRAINED_WEIGHTS)
        model.to(self.device)
        return model

    def detect(self, frame: np.ndarray) -> list:
        try:
            results = self.model.predict(
                source=frame, conf=DETECTION_CONF_THRESHOLD,
                iou=DETECTION_IOU_THRESHOLD, imgsz=INPUT_IMAGE_SIZE,
                device=self.device, verbose=False)
        except Exception as exc:
            error(f"Detection error: {exc}")
            return []

        detections = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                x1,y1,x2,y2 = box.xyxy[0].tolist()
                conf     = float(box.conf[0])
                class_id = int(box.cls[0])
                class_name = CLASS_NAMES.get(class_id,
                             result.names.get(class_id, f"class_{class_id}"))
                detections.append({"x1":x1,"y1":y1,"x2":x2,"y2":y2,
                                    "confidence":conf,"class_id":class_id,
                                    "class_name":class_name})
        return detections
