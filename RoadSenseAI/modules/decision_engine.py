# modules/decision_engine.py
# Rule-based driving decision support.
# This system does NOT control the vehicle.
# Final action is always taken by the human driver.
from config import DECISION_THRESHOLDS

ACTIONS = ["Brake Immediately","Slow Down","Change Lane","Maintain Lane","Proceed"]

class DecisionEngine:
    """
    Recommends one driving action based on the highest-priority hazard.
    """

    def decide(self, scored_detections: list) -> dict:
        """
        Parameters
        ----------
        scored_detections : list sorted by risk_score descending

        Returns
        -------
        dict with keys: action, primary_hazard, risk_score, risk_level
        """
        if not scored_detections:
            return {"action":"Proceed","primary_hazard":None,
                    "risk_score":0,"risk_level":"Very Low"}

        primary = scored_detections[0]
        score   = primary["risk_score"]
        dist    = primary.get("distance","")
        pos     = primary.get("position","")
        cls     = primary.get("class_name","")
        motion  = primary.get("motion","")

        action = self._rule(score, dist, pos, cls, motion, scored_detections)
        return {"action":action,"primary_hazard":primary,
                "risk_score":score,"risk_level":primary.get("risk_level","Low")}

    def _rule(self, score, dist, pos, cls, motion, all_dets) -> str:
        t = DECISION_THRESHOLDS

        # Critical risk → Brake
        if score >= t["brake"]:
            return "Brake Immediately"

        # High risk pedestrian/cyclist approaching in center → Brake
        if score >= t["slow_down"] and cls in ("Pedestrian","Cyclist") \
                and motion == "Approaching" and pos == "Center":
            return "Brake Immediately"

        # High risk in center lane → Slow Down or Change Lane
        if score >= t["slow_down"]:
            if pos == "Center":
                # Check if a side is clear (no high-risk object on left/right)
                side_clear = all(d["position"] != "Left" or d["risk_score"] < 40
                                 for d in all_dets[1:])
                if side_clear:
                    return "Change Lane"
            return "Slow Down"

        # Medium risk in center
        if score >= t["change_lane"] and pos == "Center":
            return "Slow Down"

        # Low risk
        if score >= t["maintain"]:
            return "Maintain Lane"

        return "Proceed"
