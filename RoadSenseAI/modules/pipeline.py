# modules/pipeline.py
"""
Full detection → tracking → risk → decision pipeline.
Call process_frame() for every incoming frame.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from modules.tracker        import ByteTracker
from modules.risk_engine    import RiskEngine
from modules.decision_engine import DecisionEngine
from utils.visualization    import draw_all_detections, draw_action_overlay, draw_fps
from utils.fps_counter      import FPSCounter
from utils.logger           import info, log_detection
import torch, os

class Pipeline:
    def __init__(self):
        self.tracker  = ByteTracker()
        self.risk     = RiskEngine()
        self.decision = DecisionEngine()
        self.fps      = FPSCounter()
        info("Pipeline ready.")

    def process_frame(self, frame: np.ndarray) -> tuple:
        """
        Returns
        -------
        annotated_frame, scored_detections, decision_result, fps_value
        """
        h, w = frame.shape[:2]

        # Track
        tracked = self.tracker.update(frame)

        # Score
        scored = self.risk.score_all(tracked, w, h)

        # Decide
        result = self.decision.decide(scored)

        # Log top hazard
        if scored:
            top = scored[0]
            log_detection(top.get("track_id",-1), top.get("class_name",""),
                          top.get("confidence",0), top.get("distance",""),
                          top.get("motion",""), top.get("severity",""),
                          top.get("risk_score",0), top.get("risk_level",""),
                          result["action"])

        # Annotate
        annotated = draw_all_detections(frame.copy(), scored)
        annotated = draw_action_overlay(annotated, result["action"],
                                        result["risk_score"])
        self.fps.tick()
        annotated = draw_fps(annotated, self.fps.fps)

        return annotated, scored, result, self.fps.fps

    def reset(self):
        self.tracker.reset()
        self.fps.reset()
