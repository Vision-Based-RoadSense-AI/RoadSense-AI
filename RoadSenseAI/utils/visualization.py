# utils/visualization.py
import cv2
import numpy as np
from config import BBOX_THICKNESS, FONT_SCALE

CLASS_COLORS = {
    "Pedestrian": (0,   255, 100),
    "Vehicle":    (0,   180, 255),
    "Cyclist":    (255, 165,   0),
    "Pothole":    (0,    50, 255),
}
RISK_COLORS = {
    "Very Low":  (180, 255, 180),
    "Low":       (100, 255, 100),
    "Medium":    (0,   200, 255),
    "High":      (0,   100, 255),
    "Critical":  (0,     0, 255),
}

def _color(class_name, risk_level):
    if risk_level in ("High", "Critical"):
        return RISK_COLORS.get(risk_level, (0, 0, 255))
    return CLASS_COLORS.get(class_name, (200, 200, 200))

def draw_detection(frame: np.ndarray, det: dict) -> np.ndarray:
    x1,y1,x2,y2 = int(det["x1"]),int(det["y1"]),int(det["x2"]),int(det["y2"])
    cls   = det.get("class_name","Unknown")
    tid   = det.get("track_id",-1)
    conf  = det.get("confidence",0.0)
    risk  = det.get("risk_score",0)
    level = det.get("risk_level","Low")
    dist  = det.get("distance","")
    color = _color(cls, level)

    cv2.rectangle(frame,(x1,y1),(x2,y2),color,BBOX_THICKNESS)

    lines = [f"{cls} #{tid}  Risk:{risk}%", f"Conf:{conf:.2f}  {level}", f"{dist}"]
    font  = cv2.FONT_HERSHEY_SIMPLEX
    pad   = 4

    # Measure each line to get exact box size
    line_sizes = [cv2.getTextSize(l, font, FONT_SCALE, 1)[0] for l in lines]
    box_w = max(s[0] for s in line_sizes) + pad * 2
    lh    = max(s[1] for s in line_sizes) + pad
    box_h = lh * len(lines) + pad

    # Place label above bbox; fall back to inside-top if not enough room
    if y1 - box_h >= 0:
        by1, by2 = y1 - box_h, y1
    else:
        by1, by2 = y1, y1 + box_h

    bx2 = min(x1 + box_w, frame.shape[1])
    cv2.rectangle(frame, (x1, by1), (bx2, by2), color, -1)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (x1 + pad, by1 + pad + (i + 1) * lh - 2),
                    font, FONT_SCALE, (0, 0, 0), 1, cv2.LINE_AA)
    return frame

def draw_all_detections(frame, detections):
    for d in detections:
        frame = draw_detection(frame, d)
    return frame

def draw_action_overlay(frame: np.ndarray, action: str, risk_score: int) -> np.ndarray:
    h,w = frame.shape[:2]
    bg = {"Brake Immediately":(0,0,200),"Slow Down":(0,100,220),
          "Change Lane":(0,165,255)}.get(action,(50,150,50))
    overlay = frame.copy()
    cv2.rectangle(overlay,(0,h-50),(w,h),bg,-1)
    cv2.addWeighted(overlay,0.75,frame,0.25,0,frame)
    cv2.putText(frame,f"ACTION: {action.upper()}  Risk:{risk_score}/100",
                (10,h-15),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2,cv2.LINE_AA)
    return frame

def draw_fps(frame: np.ndarray, fps: float) -> np.ndarray:
    text = f"FPS:{fps:.1f}"
    (tw,_),_ = cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,0.6,2)
    h,w = frame.shape[:2]
    cv2.putText(frame,text,(w-tw-10,25),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2,cv2.LINE_AA)
    return frame
