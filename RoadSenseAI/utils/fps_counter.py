# utils/fps_counter.py
import time
from collections import deque

class FPSCounter:
    """Measures real FPS using a sliding window."""
    def __init__(self, window: int = 30):
        self._timestamps: deque = deque(maxlen=window)

    def tick(self):
        self._timestamps.append(time.perf_counter())

    @property
    def fps(self) -> float:
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        return 0.0 if elapsed <= 0 else (len(self._timestamps) - 1) / elapsed

    def reset(self):
        self._timestamps.clear()
