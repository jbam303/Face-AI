"""
ui/hud.py — OpenCV HUD overlay.

Draws a semi-transparent sidebar with:
  - FPS counter
  - System status (IDLE / DETECTING / REGISTERING)
  - Registered persons list
  - Last detection info
  - Alert banner for unknowns
  - Controls help
"""
import cv2
import numpy as np
import time

# ── Colors (BGR) ────────────────────────────────────────────────────────────
C_GREEN   = (80, 220, 80)
C_RED     = (60, 60, 220)
C_ORANGE  = (30, 165, 255)
C_WHITE   = (240, 240, 240)
C_GRAY    = (140, 140, 140)
C_DARK    = (20, 20, 20)
C_PANEL   = (18, 18, 28)       # sidebar background

PANEL_W = 280
FONT    = cv2.FONT_HERSHEY_SIMPLEX


def _alpha_rect(frame, x, y, w, h, color, alpha=0.75):
    """Draw a semi-transparent filled rectangle."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def _text(frame, txt, x, y, color=C_WHITE, scale=0.5, thickness=1):
    cv2.putText(frame, txt, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def draw_face_box(frame, bbox, name: str, score: float,
                  age: int | None = None, sex: str | None = None):
    """Draw bounding box + label for a detected face.

    Label layout:
      Line 1 (top):   name  score
      Line 2 (below): age  gender icon
    """
    x1, y1, x2, y2 = bbox.astype(int)
    is_known = name != "UNKNOWN"
    color = C_GREEN if is_known else C_RED

    # Box with rounded-corner effect (two rects offset)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # ── Name + score label ───────────────────────────────────────────────
    label = f"{name}  {score:.2f}"
    (lw, lh), _ = cv2.getTextSize(label, FONT, 0.6, 1)

    # ── Age + gender label ───────────────────────────────────────────────
    meta_parts = []
    if age is not None:
        meta_parts.append(f"{age}y")
    if sex is not None:
        icon = "\u2642" if sex == "M" else "\u2640"   # ♂ / ♀
        meta_parts.append(icon)
    meta = "  ".join(meta_parts)
    (mw, mh), _ = cv2.getTextSize(meta, FONT, 0.5, 1) if meta else ((0, 0), None)

    bg_w = max(lw, mw) + 14
    bg_h = lh + (mh + 6 if meta else 0) + 14
    _alpha_rect(frame, x1, y1 - bg_h, bg_w, bg_h, C_DARK, 0.75)

    _text(frame, label, x1 + 6, y1 - (mh + 10 if meta else 6), color, scale=0.6, thickness=1)
    if meta:
        meta_color = (180, 140, 255) if sex == "F" else (255, 180, 80)
        _text(frame, meta, x1 + 6, y1 - 4, meta_color, scale=0.5, thickness=1)


class HUD:
    def __init__(self):
        self._fps_times: list[float] = []
        self._alert_until: float = 0.0        # timestamp until alert banner shown
        self._last_detection: dict | None = None

    def set_alert(self, seconds: float = 2.0):
        self._alert_until = time.time() + seconds

    def set_last_detection(self, name: str, score: float,
                           age: int | None = None, sex: str | None = None):
        self._last_detection = {
            "name":  name,
            "score": score,
            "age":   age,
            "sex":   sex,
            "time":  time.strftime("%H:%M:%S"),
        }

    def tick(self):
        """Call once per frame to update FPS tracking."""
        now = time.time()
        self._fps_times.append(now)
        self._fps_times = [t for t in self._fps_times if now - t < 1.0]

    def fps(self) -> int:
        return len(self._fps_times)

    def draw(self, frame, persons: list[dict], status: str = "IDLE"):
        """
        Render the full HUD onto frame in-place.

        Args:
            frame:   BGR frame (modified in-place)
            persons: list of dicts from embeddings.list_persons()
            status:  "IDLE" | "DETECTING" | "REGISTERING"
        """
        h, w = frame.shape[:2]

        # ── Sidebar background ───────────────────────────────────────────
        _alpha_rect(frame, w - PANEL_W, 0, PANEL_W, h, C_PANEL, 0.82)

        x = w - PANEL_W + 12
        y = 30

        # ── FPS ─────────────────────────────────────────────────────────
        fps_color = C_GREEN if self.fps() >= 20 else C_ORANGE
        _text(frame, f"FPS: {self.fps()}", x, y, fps_color, scale=0.55, thickness=1)
        y += 24

        # ── Status ───────────────────────────────────────────────────────
        status_color = {
            "IDLE":        C_GRAY,
            "DETECTING":   C_GREEN,
            "REGISTERING": C_ORANGE,
        }.get(status, C_WHITE)
        _text(frame, f"Status: {status}", x, y, status_color, scale=0.5)
        y += 28

        # ── Divider ──────────────────────────────────────────────────────
        cv2.line(frame, (x - 4, y), (w - 8, y), C_GRAY, 1)
        y += 14

        # ── Registered persons ───────────────────────────────────────────
        _text(frame, f"Registered ({len(persons)})", x, y, C_WHITE, scale=0.48)
        y += 20
        for p in persons[:8]:   # show max 8 to avoid overflow
            _text(frame, f"  {p['name']}  [{p['count']} emb]", x, y, C_GRAY, scale=0.42)
            y += 18
        if len(persons) > 8:
            _text(frame, f"  ... +{len(persons) - 8} more", x, y, C_GRAY, scale=0.4)
            y += 18

        # ── Divider ──────────────────────────────────────────────────────
        y += 6
        cv2.line(frame, (x - 4, y), (w - 8, y), C_GRAY, 1)
        y += 14

        # ── Last detection ───────────────────────────────────────────────
        _text(frame, "Last detection", x, y, C_WHITE, scale=0.48)
        y += 18
        if self._last_detection:
            ld = self._last_detection
            ld_color = C_GREEN if ld["name"] != "UNKNOWN" else C_RED
            _text(frame, f"  {ld['name']}", x, y, ld_color, scale=0.5)
            y += 18
            _text(frame, f"  Score: {ld['score']:.3f}", x, y, C_GRAY, scale=0.42)
            y += 16
            # Age + gender
            if ld.get("age") is not None or ld.get("sex") is not None:
                age_str = f"{ld['age']}y" if ld.get("age") is not None else ""
                sex_str = ("♂ Male" if ld["sex"] == "M" else "♀ Female") if ld.get("sex") else ""
                meta_color = (180, 140, 255) if ld.get("sex") == "F" else (255, 180, 80)
                _text(frame, f"  {age_str}  {sex_str}".strip(), x, y, meta_color, scale=0.44)
                y += 16
            _text(frame, f"  {ld['time']}", x, y, C_GRAY, scale=0.42)
            y += 18
        else:
            _text(frame, "  None yet", x, y, C_GRAY, scale=0.42)
            y += 18

        # ── Controls (bottom of panel) ────────────────────────────────────
        controls_y = h - 120
        cv2.line(frame, (x - 4, controls_y), (w - 8, controls_y), C_GRAY, 1)
        controls_y += 14
        _text(frame, "Controls", x, controls_y, C_WHITE, scale=0.48)
        controls_y += 18
        for key, desc in [("[R]", "Register"), ("[D]", "Delete"), ("[L]", "Export CSV"), ("[ESC]", "Quit")]:
            _text(frame, f"  {key} {desc}", x, controls_y, C_GRAY, scale=0.4)
            controls_y += 16

        # ── Alert banner ─────────────────────────────────────────────────
        if time.time() < self._alert_until:
            progress = (self._alert_until - time.time()) / 2.0
            alpha = min(0.85, 0.5 + progress * 0.35)
            _alpha_rect(frame, 0, 0, w - PANEL_W, 56, (0, 0, 180), alpha)
            _text(frame, "⚠  UNKNOWN PERSON DETECTED", 16, 36,
                  C_WHITE, scale=0.8, thickness=2)
