"""
core/hand_engine.py — MediaPipe Hands wrapper (Tasks API, mediapipe >= 0.10).

Downloads hand_landmarker.task automatically on first run (~8MB).
Uses VIDEO running mode for smooth frame-to-frame tracking.
"""
import os
import cv2
import time
import urllib.request
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from dataclasses import dataclass

_MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
_MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "hand_landmarker.task")

# ── Landmark indices (same as MediaPipe spec) ─────────────────────────────────
WRIST       = 0
THUMB_CMC   = 1;  THUMB_MCP  = 2;  THUMB_IP  = 3;  THUMB_TIP  = 4
INDEX_MCP   = 5;  INDEX_PIP  = 6;  INDEX_DIP = 7;  INDEX_TIP  = 8
MIDDLE_MCP  = 9;  MIDDLE_PIP = 10; MIDDLE_DIP= 11; MIDDLE_TIP = 12
RING_MCP    = 13; RING_PIP   = 14; RING_DIP  = 15; RING_TIP   = 16
PINKY_MCP   = 17; PINKY_PIP  = 18; PINKY_DIP = 19; PINKY_TIP  = 20

# Skeleton connections for drawing
HAND_CONNECTIONS = [
    (WRIST, THUMB_CMC), (THUMB_CMC, THUMB_MCP), (THUMB_MCP, THUMB_IP), (THUMB_IP, THUMB_TIP),
    (WRIST, INDEX_MCP),  (INDEX_MCP, INDEX_PIP),  (INDEX_PIP, INDEX_DIP),  (INDEX_DIP, INDEX_TIP),
    (WRIST, MIDDLE_MCP), (MIDDLE_MCP,MIDDLE_PIP), (MIDDLE_PIP,MIDDLE_DIP), (MIDDLE_DIP,MIDDLE_TIP),
    (WRIST, RING_MCP),   (RING_MCP,  RING_PIP),   (RING_PIP,  RING_DIP),   (RING_DIP,  RING_TIP),
    (WRIST, PINKY_MCP),  (PINKY_MCP, PINKY_PIP),  (PINKY_PIP, PINKY_DIP),  (PINKY_DIP, PINKY_TIP),
    (INDEX_MCP, MIDDLE_MCP), (MIDDLE_MCP, RING_MCP), (RING_MCP, PINKY_MCP),
]


@dataclass
class HandResult:
    landmarks:  list   # [(x_px, y_px), ...] len=21
    handedness: str    # "Left" | "Right"


class HandEngine:
    def __init__(self):
        """All settings come from config.yaml hands section."""
        from config import CFG
        cfg            = CFG.get("hands", {})
        max_hands      = cfg.get("max_hands", 2)
        detection_conf = cfg.get("detection_confidence", 0.50)
        tracking_conf  = cfg.get("tracking_confidence",  0.40)

        model_path = os.path.abspath(_MODEL_PATH)
        if not os.path.exists(model_path):
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            print("[HandEngine] Downloading hand_landmarker.task (~8 MB)...")
            urllib.request.urlretrieve(_MODEL_URL, model_path)
            print("[HandEngine] Model ready.")

        base  = mp_python.BaseOptions(model_asset_path=model_path)
        opts  = mp_vision.HandLandmarkerOptions(
            base_options                 = base,
            running_mode                 = mp_vision.RunningMode.VIDEO,
            num_hands                    = max_hands,
            min_hand_detection_confidence= detection_conf,
            min_hand_presence_confidence = 0.5,
            min_tracking_confidence      = tracking_conf,
        )
        self._detector  = mp_vision.HandLandmarker.create_from_options(opts)
        self._start_ms  = int(time.time() * 1000)

    def process(self, frame) -> list[HandResult]:
        """Run hand landmark detection on a BGR frame."""
        h, w = frame.shape[:2]
        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img   = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms    = int(time.time() * 1000) - self._start_ms

        result = self._detector.detect_for_video(mp_img, ts_ms)

        hands = []
        if result.hand_landmarks:
            for i, lm_list in enumerate(result.hand_landmarks):
                handedness = "Right"
                if result.handedness and i < len(result.handedness):
                    handedness = result.handedness[i][0].display_name
                lm_px = [(int(lm.x * w), int(lm.y * h)) for lm in lm_list]
                hands.append(HandResult(landmarks=lm_px, handedness=handedness))
        return hands

    def close(self):
        self._detector.close()
