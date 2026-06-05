"""
io/camera.py — Video source abstraction.

Supports:
  - Local webcam (source = int, e.g. 0)
  - IP camera / ESP32-CAM / RTSP stream (source = URL string)
  - Video file (source = path string)

Auto-reconnect logic for network streams.
"""
import cv2
import time
from config import CFG


class CameraSource:
    def __init__(self):
        cfg = CFG["camera"]
        self._source = cfg["source"]
        self._width = cfg["width"]
        self._height = cfg["height"]
        self._cap: cv2.VideoCapture | None = None
        self._connect()

    def _connect(self):
        if self._cap:
            self._cap.release()
        self._cap = cv2.VideoCapture(self._source)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)

    def read(self) -> tuple[bool, any]:
        """
        Read a frame. On failure from a network source, attempt reconnect once.
        Returns (success, frame).
        """
        ret, frame = self._cap.read()
        if not ret and isinstance(self._source, str):
            # Network stream lost — try to reconnect
            time.sleep(1)
            self._connect()
            ret, frame = self._cap.read()
        return ret, frame

    def release(self):
        if self._cap:
            self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()
