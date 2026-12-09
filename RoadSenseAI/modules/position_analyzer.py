# modules/position_analyzer.py
# Simple horizontal thirds classifier. Not true lane detection.

class PositionAnalyzer:
    def classify(self, x1, x2, frame_width) -> str:
        if frame_width <= 0:
            return "Unknown"
        cx = (x1+x2)/2
        third = frame_width/3
        if cx < third:       return "Left"
        elif cx < 2*third:   return "Center"
        else:                return "Right"

    def position_score(self, label: str) -> float:
        return {"Center":1.00,"Left":0.50,"Right":0.50,"Unknown":0.50}.get(label, 0.50)
