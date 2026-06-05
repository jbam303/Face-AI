"""
core/gesture.py — Stateless gesture classifier.

Classifies one hand's 21 pixel-coordinate landmarks into a Gesture.

Pinch distance is normalized by hand size (wrist→middle MCP) so thresholds
are consistent regardless of how close the hand is to the camera.

Gesture map:
  INDEX only up          → DRAW
  INDEX + MIDDLE up      → ERASE  (also SCISSORS in RPS)
  Pinch tight (< 0.15)  → PINCH_COLOR  (color wheel)
  Pinch loose (< 0.35)  → PINCH_SIZE   (brush size)
  All fingers down       → CLEAR  (also ROCK in RPS)
  4+ fingers up          → PAUSE  (also PAPER in RPS)
  else                   → IDLE
"""
import math
from enum import Enum
from core.hand_engine import (
    THUMB_TIP, THUMB_MCP, THUMB_IP,
    INDEX_TIP, INDEX_PIP, INDEX_MCP,
    MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP,
    RING_TIP, RING_PIP,
    PINKY_TIP, PINKY_PIP,
    WRIST,
)


class Gesture(Enum):
    IDLE         = "idle"
    DRAW         = "draw"          # ☝️  index only
    ERASE        = "erase"         # ✌️  index + middle
    PINCH_COLOR  = "pinch_color"   # 🤏  tight pinch → color wheel
    PINCH_SIZE   = "pinch_size"    # 🤏  loose pinch → brush size
    CLEAR        = "clear"         # ✊  fist
    PAUSE        = "pause"         # 🖐️  open hand


# RPS aliases (same gestures, different context)
GESTURE_TO_RPS = {
    Gesture.CLEAR: "Rock",
    Gesture.PAUSE: "Paper",
    Gesture.ERASE: "Scissors",
}

# Normalized pinch thresholds (pinch_dist / hand_size)
_TIGHT = 0.18
_LOOSE = 0.40


def _dist(a: tuple, b: tuple) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def hand_size(lm: list) -> float:
    """Wrist → Middle MCP distance, used as a scale reference."""
    return max(_dist(lm[WRIST], lm[MIDDLE_MCP]), 1.0)


def pinch_distance_norm(lm: list) -> float:
    """Normalized thumb-index tip distance (0 = touching, 1 = fully open)."""
    raw = _dist(lm[THUMB_TIP], lm[INDEX_TIP])
    return raw / hand_size(lm)


def pinch_distance_px(lm: list) -> float:
    return _dist(lm[THUMB_TIP], lm[INDEX_TIP])


def pinch_midpoint(lm: list) -> tuple[int, int]:
    tx, ty = lm[THUMB_TIP]
    ix, iy = lm[INDEX_TIP]
    return ((tx + ix) // 2, (ty + iy) // 2)


def _finger_up(lm: list, tip: int, pip: int) -> bool:
    """True when fingertip is above PIP joint (screen y-axis: up = smaller y)."""
    return lm[tip][1] < lm[pip][1]


def _thumb_up(lm: list, handedness: str) -> bool:
    if handedness == "Right":
        return lm[THUMB_TIP][0] < lm[THUMB_IP][0]
    return lm[THUMB_TIP][0] > lm[THUMB_IP][0]


def classify(lm: list, handedness: str = "Right") -> Gesture:
    """Classify landmarks into a Gesture. Pure function — no side effects."""
    pd = pinch_distance_norm(lm)

    # Pinch gestures: only when index is somewhat extended (above its MCP).
    # This distinguishes pinch from a fist where thumb and index may also be close.
    index_extended = lm[INDEX_TIP][1] < lm[INDEX_MCP][1]

    if pd < _TIGHT and index_extended:
        return Gesture.PINCH_COLOR

    if pd < _LOOSE and index_extended:
        mid_down  = not _finger_up(lm, MIDDLE_TIP, MIDDLE_PIP)
        ring_down = not _finger_up(lm, RING_TIP,   RING_PIP)
        if mid_down and ring_down:
            return Gesture.PINCH_SIZE

    index  = _finger_up(lm, INDEX_TIP,  INDEX_PIP)
    middle = _finger_up(lm, MIDDLE_TIP, MIDDLE_PIP)
    ring   = _finger_up(lm, RING_TIP,   RING_PIP)
    pinky  = _finger_up(lm, PINKY_TIP,  PINKY_PIP)
    thumb  = _thumb_up(lm, handedness)

    fingers_up = sum([index, middle, ring, pinky])

    if fingers_up == 0 and not thumb:
        return Gesture.CLEAR          # Fist / Rock

    if index and not middle and not ring and not pinky:
        return Gesture.DRAW           # Index only

    if index and middle and not ring and not pinky:
        return Gesture.ERASE          # Two fingers / Scissors

    if fingers_up >= 4:
        return Gesture.PAUSE          # Open hand / Paper

    return Gesture.IDLE
