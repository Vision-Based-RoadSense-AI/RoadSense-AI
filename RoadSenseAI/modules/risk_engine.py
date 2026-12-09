# modules/risk_engine.py
from config import RISK_WEIGHTS, OBJECT_TYPE_RISK, RISK_LEVELS
from modules.distance_estimator import DistanceEstimator
from modules.motion_estimator   import MotionEstimator
from modules.pothole_severity   import PotholeSeverityEstimator
from modules.position_analyzer  import PositionAnalyzer

class RiskEngine:
    """Weighted multi-factor risk scorer. Score range: 0–100."""

    def __init__(self):
        self._dist     = DistanceEstimator()
        self._motion   = MotionEstimator()
        self._severity = PotholeSeverityEstimator()
        self._position = PositionAnalyzer()

    def score(self, detection: dict, frame_width: int, frame_height: int) -> dict:
        x1,y1,x2,y2 = detection["x1"],detection["y1"],detection["x2"],detection["y2"]
        cls  = detection.get("class_name","Vehicle")
        conf = detection.get("confidence",1.0)
        pc   = detection.get("prev_center",((x1+x2)/2,(y1+y2)/2))
        cc   = detection.get("curr_center", ((x1+x2)/2,(y1+y2)/2))

        dist_label = self._dist.estimate(y1, y2, frame_height)
        d_score    = self._dist.distance_score(dist_label)

        mot_label  = self._motion.estimate(pc, cc)
        m_score    = self._motion.motion_score(mot_label)

        obj_score  = OBJECT_TYPE_RISK.get(cls, 0.50)

        if cls == "Pothole":
            sev_label = self._severity.estimate(x1,y1,x2,y2,frame_width,frame_height,conf)
            sev_score = self._severity.severity_score(sev_label)
        else:
            sev_label = "-"; sev_score = 0.0

        pos_label = self._position.classify(x1, x2, frame_width)
        pos_score = self._position.position_score(pos_label)

        w = RISK_WEIGHTS
        raw = (w["distance"]*d_score + w["object_type"]*obj_score +
               w["motion"]*m_score   + w["severity"]*sev_score +
               w["position"]*pos_score)
        risk_score = min(100, max(0, int(round(raw*100))))
        risk_level = self._get_level(risk_score)

        detection.update({"distance":dist_label,"motion":mot_label,
                          "severity":sev_label,"position":pos_label,
                          "risk_score":risk_score,"risk_level":risk_level})
        return detection

    @staticmethod
    def _get_level(score: int) -> str:
        for level,(lo,hi) in RISK_LEVELS.items():
            if lo <= score <= hi:
                return level
        return "Unknown"

    def score_all(self, detections, frame_width, frame_height) -> list:
        scored = [self.score(d, frame_width, frame_height) for d in detections]
        return sorted(scored, key=lambda d: d["risk_score"], reverse=True)
