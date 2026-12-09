# modules/camera_manager.py
import cv2
import numpy as np
from config import CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS
from utils.logger import info, warning, error

class CameraManager:
    """Manages webcam / USB RGB camera via OpenCV."""

    def __init__(self, camera_index: int = 0):
        self.camera_index = camera_index
        self._cap = None
        self.status = "Camera Stopped"

    def open(self) -> bool:
        try:
            self._cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not self._cap.isOpened():
                self._cap = cv2.VideoCapture(self.camera_index)
            if not self._cap.isOpened():
                self.status = "Camera Not Available"
                warning(f"Camera {self.camera_index} could not be opened.")
                return False
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAMERA_WIDTH)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
            self._cap.set(cv2.CAP_PROP_FPS,          CAMERA_FPS)
            self.status = "Camera Running"
            info(f"Camera {self.camera_index} opened.")
            return True
        except Exception as exc:
            self.status = "Camera Not Available"
            error(f"Camera open error: {exc}")
            return False

    def read_frame(self):
        if self._cap is None or not self._cap.isOpened():
            self.status = "Camera Not Available"
            return False, None
        try:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                self.status = "Camera Not Available"
                return False, None
            return True, frame
        except Exception as exc:
            error(f"Frame read error: {exc}")
            return False, None

    def release(self):
        if self._cap:
            self._cap.release()
            self._cap = None
        self.status = "Camera Stopped"
        info("Camera released.")

    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @staticmethod
    def list_available_cameras(max_test: int = 5) -> list:
        available = []
        for idx in range(max_test):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                available.append(idx)
                cap.release()
        if not available:
            for idx in range(max_test):
                cap = cv2.VideoCapture(idx)
                if cap.isOpened():
                    available.append(idx)
                    cap.release()
        return available
