"""
ui/painter.py — Multi-hand Air Painter with polar color wheel.

Supports up to N simultaneous hands, each with independent:
  - Color (HSV, selectable via polar color wheel)
  - Brush size (controlled by loose pinch)
  - Drawing cursor and prev_draw for smooth strokes

All hands share a single canvas (one collaborative drawing surface).

Color wheel (Opción B — polar):
  PINCH_COLOR (tight pinch) → color wheel appears centered at the initial
  pinch origin. Moving the hand in any direction selects the color:
    - Angle from origin → Hue
    - Distance from origin → Saturation
  Releasing the pinch locks the color.

Gestures per hand:
  DRAW        → draw circle + smooth line at index tip
  ERASE       → large erase circle at index tip
  PINCH_COLOR → color wheel interaction
  PINCH_SIZE  → brush size from pinch distance
  CLEAR       → hold 0.6s to clear the entire canvas
  PAUSE/IDLE  → no drawing

Hand assignment:
  Hands are sorted by wrist X each frame for stable left-to-right indexing.
  Index 0 = leftmost hand, index 1 = next, etc.
"""
import cv2
import numpy as np
import math
import time
from dataclasses import dataclass, field

from core.gesture import Gesture, pinch_midpoint, pinch_distance_norm
from core.hand_engine import INDEX_TIP, INDEX_MCP, WRIST, HAND_CONNECTIONS

FONT = cv2.FONT_HERSHEY_SIMPLEX

MIN_BRUSH    = 3
MAX_BRUSH    = 35
WHEEL_RADIUS = 80
CLEAR_HOLD_S = 0.6

# Default HSV color per hand slot (hue, sat, val)
_HAND_COLORS = [
    (100, 220, 220),   # Blue-cyan     hand 0
    (10,  230, 230),   # Orange        hand 1
    (140, 200, 210),   # Purple-violet hand 2
    (35,  220, 220),   # Yellow        hand 3
]

# Skeleton fingertip indices (drawn larger)
_FINGERTIPS = {4, 8, 12, 16, 20}


@dataclass
class _HandState:
    hue:          int   = 100
    sat:          int   = 220
    val:          int   = 220
    brush:        int   = 8
    color:        tuple = field(default_factory=lambda: (220, 80, 0))
    wheel_active: bool  = False
    wheel_origin: tuple = None
    prev_draw:    tuple = None
    clear_since:  float = 0.0


class AirPainter:
    def __init__(self, frame_shape: tuple):
        h, w = frame_shape[:2]
        self.canvas = np.zeros((h, w, 3), dtype=np.uint8)

        # Per-hand state keyed by stable slot index (sorted by wrist X)
        self._states: dict[int, _HandState] = {}

        # Pre-render the color wheel (shared across all hands)
        self._wheel_img, self._wheel_mask, self._wd = self._build_wheel(WHEEL_RADIUS)

    # ── Public API ────────────────────────────────────────────────────────────

    def clear(self):
        self.canvas[:] = 0
        for s in self._states.values():
            s.prev_draw   = None
            s.wheel_active = False

    def update(self, hands: list, gestures: list):
        """
        Update painter state for all detected hands.

        hands:    list[HandResult] — sorted by X will be done here
        gestures: list[Gesture]   — parallel to hands
        """
        now = time.time()
        if not hands:
            for s in self._states.values():
                s.prev_draw    = None
                s.wheel_active = False
                s.clear_since  = 0.0
            return

        # Sort by wrist X for stable slot assignment
        paired = sorted(zip(hands, gestures),
                        key=lambda hg: hg[0].landmarks[WRIST][0])

        active_slots = set(range(len(paired)))

        # Reset slots for hands that disappeared
        for slot in list(self._states.keys()):
            if slot not in active_slots:
                s = self._states[slot]
                s.prev_draw    = None
                s.wheel_active = False
                s.clear_since  = 0.0

        for slot, (hand, gesture) in enumerate(paired):
            if slot not in self._states:
                self._states[slot] = self._make_state(slot)
            self._update_hand(slot, hand, gesture, now)

    def composite(self, frame):
        """Blend canvas onto frame in-place. Black pixels = transparent."""
        mask    = np.any(self.canvas > 10, axis=2)
        blended = cv2.addWeighted(frame, 0.35, self.canvas, 0.65, 0)
        frame[mask] = blended[mask]

    def draw_ui(self, frame, hands: list, gestures: list):
        """Render per-hand skeleton, cursors, color wheels, and indicators."""
        if not hands:
            self._draw_all_indicators(frame)
            return

        paired = sorted(zip(hands, gestures),
                        key=lambda hg: hg[0].landmarks[WRIST][0])

        for slot, (hand, gesture) in enumerate(paired):
            state = self._states.get(slot)
            if state is None:
                continue
            self._draw_skeleton(frame, hand.landmarks, state.color)
            self._draw_cursor(frame, hand, gesture, state)
            if state.wheel_active:
                self._draw_wheel(frame, state)

        self._draw_all_indicators(frame)

    # ── Internal ─────────────────────────────────────────────────────────────

    def _make_state(self, slot: int) -> _HandState:
        h, s, v = _HAND_COLORS[slot % len(_HAND_COLORS)]
        color   = self._to_bgr(h, s, v)
        return _HandState(hue=h, sat=s, val=v, color=color)

    def _update_hand(self, slot: int, hand, gesture: Gesture, now: float):
        state = self._states[slot]
        lm    = hand.landmarks
        tip   = lm[INDEX_TIP]
        mid   = pinch_midpoint(lm)
        pd    = pinch_distance_norm(lm)

        # Pinch check: index must be extended (tip above MCP)
        index_extended = lm[INDEX_TIP][1] < lm[INDEX_MCP][1]

        if gesture == Gesture.PINCH_COLOR:
            if not state.wheel_active:
                state.wheel_origin = mid
                state.wheel_active = True
            self._update_color(state, mid)
            state.prev_draw   = None
            state.clear_since = 0.0

        elif gesture == Gesture.PINCH_SIZE:
            state.wheel_active = False
            t = max(0, min(1, (pd - 0.18) / (0.40 - 0.18)))
            state.brush = int(MIN_BRUSH + t * (MAX_BRUSH - MIN_BRUSH))
            state.prev_draw   = None
            state.clear_since = 0.0

        elif gesture == Gesture.DRAW:
            state.wheel_active = False
            state.clear_since  = 0.0
            if state.prev_draw:
                cv2.line(self.canvas, state.prev_draw, tip,
                         state.color, state.brush * 2)
            cv2.circle(self.canvas, tip, state.brush, state.color, -1)
            state.prev_draw = tip

        elif gesture == Gesture.ERASE:
            state.wheel_active = False
            state.clear_since  = 0.0
            cv2.circle(self.canvas, tip, state.brush * 3, (0, 0, 0), -1)
            state.prev_draw = None

        elif gesture == Gesture.CLEAR:
            state.wheel_active = False
            state.prev_draw    = None
            if state.clear_since == 0.0:
                state.clear_since = now
            elif now - state.clear_since >= CLEAR_HOLD_S:
                self.clear()
        else:
            state.wheel_active = False
            state.prev_draw    = None
            state.clear_since  = 0.0

    # ── Drawing helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _to_bgr(h: int, s: int, v: int) -> tuple:
        hsv = np.array([[[h, s, v]]], dtype=np.uint8)
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
        return (int(bgr[0]), int(bgr[1]), int(bgr[2]))

    def _update_color(self, state: _HandState, pos: tuple):
        if state.wheel_origin is None:
            return
        ox, oy = state.wheel_origin
        dx = pos[0] - ox
        dy = pos[1] - oy
        dist  = math.hypot(dx, dy)
        angle = (math.degrees(math.atan2(dy, dx)) + 360) % 360
        state.hue   = int(angle / 2)
        state.sat   = int(min(255, (dist / WHEEL_RADIUS) * 255))
        state.color = self._to_bgr(state.hue, state.sat, state.val)

    @staticmethod
    def _build_wheel(radius: int):
        """Vectorized HSV color wheel."""
        d  = radius * 2 + 4
        cx = cy = d // 2
        yy, xx  = np.mgrid[0:d, 0:d]
        dx      = (xx - cx).astype(float)
        dy      = (yy - cy).astype(float)
        dist    = np.hypot(dx, dy)
        angle   = (np.degrees(np.arctan2(dy, dx)) + 360) % 360
        hue     = (angle / 2).astype(np.uint8)
        sat     = np.clip(dist / radius * 255, 0, 255).astype(np.uint8)
        val     = np.full_like(hue, 210)
        hsv_img = np.stack([hue, sat, val], axis=2)
        bgr_img = cv2.cvtColor(hsv_img, cv2.COLOR_HSV2BGR)
        bgr_img[dist <= 12] = [255, 255, 255]            # white center
        alpha   = np.where(dist <= radius, 210, 0).astype(np.uint8)
        return bgr_img, alpha, d

    def _draw_wheel(self, frame, state: _HandState):
        if state.wheel_origin is None:
            return
        h_f, w_f = frame.shape[:2]
        ox, oy   = state.wheel_origin
        r        = self._wd // 2
        img, alpha, d = self._wheel_img, self._wheel_mask, self._wd

        fx1 = max(0, ox - r);  fy1 = max(0, oy - r)
        fx2 = min(w_f, ox + r); fy2 = min(h_f, oy + r)
        ix1 = fx1 - (ox - r);  iy1 = fy1 - (oy - r)
        ix2 = ix1 + (fx2 - fx1); iy2 = iy1 + (fy2 - fy1)
        if fx2 <= fx1 or fy2 <= fy1:
            return

        roi  = frame[fy1:fy2, fx1:fx2].astype(float)
        wc   = img[iy1:iy2, ix1:ix2].astype(float)
        a    = alpha[iy1:iy2, ix1:ix2].astype(float)[:, :, np.newaxis] / 255.0
        frame[fy1:fy2, fx1:fx2] = (wc * a + roi * (1 - a)).astype(np.uint8)

        # Outer ring in hand's color
        cv2.circle(frame, (ox, oy), WHEEL_RADIUS + 2, state.color, 2)

        # Selection dot
        ang_rad   = math.radians(state.hue * 2)
        sat_ratio = state.sat / 255.0
        ix_dot    = ox + int(sat_ratio * WHEEL_RADIUS * math.cos(ang_rad))
        iy_dot    = oy + int(sat_ratio * WHEEL_RADIUS * math.sin(ang_rad))
        cv2.circle(frame, (ix_dot, iy_dot), 9, (255, 255, 255), 2)
        cv2.circle(frame, (ix_dot, iy_dot), 6, state.color, -1)

        cv2.putText(frame, "Move hand to pick color",
                    (ox - WHEEL_RADIUS, oy + WHEEL_RADIUS + 18),
                    FONT, 0.40, (200, 200, 200), 1, cv2.LINE_AA)

    def _draw_cursor(self, frame, hand, gesture: Gesture, state: _HandState):
        lm  = hand.landmarks
        tip = lm[INDEX_TIP]
        mid = pinch_midpoint(lm)

        if state.wheel_active:
            cv2.circle(frame, mid, 8,  state.color,     -1)
            cv2.circle(frame, mid, 10, (255, 255, 255),  1)
            return

        if gesture == Gesture.DRAW:
            cv2.circle(frame, tip, state.brush, state.color, 2)
            cv2.circle(frame, tip, 3,           state.color, -1)

        elif gesture == Gesture.ERASE:
            r = state.brush * 3
            cv2.circle(frame, tip, r, (120, 120, 120), 2)
            cv2.putText(frame, "ERASE", (tip[0] - 22, tip[1] - r - 5),
                        FONT, 0.40, (180, 180, 180), 1, cv2.LINE_AA)

        elif gesture == Gesture.PINCH_SIZE:
            cv2.circle(frame, mid, state.brush, state.color, -1)
            cv2.putText(frame, f"SIZE {state.brush}px", (mid[0] + 14, mid[1] + 5),
                        FONT, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

        elif gesture == Gesture.CLEAR:
            held = time.time() - state.clear_since if state.clear_since > 0 else 0
            pct  = min(1.0, held / CLEAR_HOLD_S)
            h_f, w_f = frame.shape[:2]
            bar_w = int(w_f * 0.38)
            bx    = w_f // 2 - bar_w // 2
            by    = h_f - 32
            cv2.rectangle(frame, (bx, by), (bx + bar_w, by + 14), (30, 30, 30), -1)
            cv2.rectangle(frame, (bx, by), (bx + int(bar_w * pct), by + 14),
                          (60, 60, 220), -1)
            cv2.putText(frame, "Hold fist to CLEAR CANVAS",
                        (bx, by - 7), FONT, 0.42, (180, 180, 180), 1, cv2.LINE_AA)

    def _draw_skeleton(self, frame, lm: list, color: tuple):
        """Subtle hand skeleton in the hand's current color."""
        dim_color = tuple(int(c * 0.4) for c in color)
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, lm[a], lm[b], dim_color, 1, cv2.LINE_AA)
        for i, pt in enumerate(lm):
            r = 4 if i in _FINGERTIPS else 2
            cv2.circle(frame, pt, r, (140, 140, 140), -1)

    def _draw_all_indicators(self, frame):
        """One brush indicator per active hand slot, stacked bottom-left."""
        h_f = frame.shape[0]
        if not self._states:
            return
        for slot, state in sorted(self._states.items()):
            bx = 14 + slot * 58
            by = h_f - 62
            cv2.rectangle(frame, (bx, by), (bx + 48, by + 48), (30, 30, 30), -1)
            cv2.rectangle(frame, (bx, by), (bx + 48, by + 48),
                          state.color, 1)
            cv2.circle(frame, (bx + 24, by + 24),
                       min(20, state.brush), state.color, -1)
            cv2.putText(frame, f"H{slot+1} {state.brush}px",
                        (bx, by - 5), FONT, 0.32, state.color, 1, cv2.LINE_AA)
