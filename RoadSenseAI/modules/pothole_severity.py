# modules/pothole_severity.py
# NOTE: Image-based estimate only. Not a physical measurement.

class PotholeSeverityEstimator:
    HIGH_AREA_RATIO   = 0.04
    MEDIUM_AREA_RATIO = 0.015

    def estimate(self, x1, y1, x2, y2, frame_width, frame_height, confidence=1.0) -> str:
        frame_area = frame_width * frame_height
        if frame_area <= 0:
            return "Low"
        ratio = ((x2-x1)*(y2-y1)) / frame_area
        if confidence < 0.50:
            ratio *= 0.75
        if ratio >= self.HIGH_AREA_RATIO:   return "High"
        elif ratio >= self.MEDIUM_AREA_RATIO: return "Medium"
        else:                               return "Low"

    def severity_score(self, label: str) -> float:
        return {"High":1.0,"Medium":0.55,"Low":0.20,"-":0.0}.get(label, 0.0)
