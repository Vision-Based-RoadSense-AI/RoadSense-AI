# modules/motion_estimator.py
import math

class MotionEstimator:
    STATIONARY_THRESHOLD  = 4
    APPROACHING_THRESHOLD = 8

    def estimate(self, prev_center, curr_center,
                 prev_bbox_h=0, curr_bbox_h=0) -> str:
        dx = curr_center[0] - prev_center[0]
        dy = curr_center[1] - prev_center[1]
        disp = math.hypot(dx, dy)
        if disp < self.STATIONARY_THRESHOLD:
            return "Stationary"
        if curr_bbox_h > 0 and prev_bbox_h > 0:
            if curr_bbox_h > prev_bbox_h * 1.04: return "Approaching"
            if curr_bbox_h < prev_bbox_h * 0.96: return "Moving Away"
        if dy > self.APPROACHING_THRESHOLD:  return "Approaching"
        if dy < -self.APPROACHING_THRESHOLD: return "Moving Away"
        return "Stationary"

    def motion_score(self, label: str) -> float:
        return {"Approaching":1.00,"Stationary":0.40,
                "Moving Away":0.10,"Unknown":0.30}.get(label, 0.30)
