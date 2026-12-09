# modules/distance_estimator.py
# NOTE: Approximate relative distance via bounding-box geometry.
# NOT LiDAR / stereo / GPS based.
from config import DISTANCE_THRESHOLDS

class DistanceEstimator:
    def estimate(self, y1, y2, frame_height) -> str:
        if frame_height <= 0:
            return "Unknown"
        ratio = (y2 - y1) / frame_height
        if ratio >= DISTANCE_THRESHOLDS["very_close"]: return "Very Close"
        elif ratio >= DISTANCE_THRESHOLDS["close"]:    return "Close"
        elif ratio >= DISTANCE_THRESHOLDS["medium"]:   return "Medium"
        else:                                          return "Far"

    def distance_score(self, label: str) -> float:
        return {"Very Close":1.00,"Close":0.75,"Medium":0.45,
                "Far":0.15,"Unknown":0.30}.get(label, 0.30)
