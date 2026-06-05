"""
ui/rps_game.py — Rock Paper Scissors mini-game.

State machine:
  IDLE → COUNTDOWN (3s animation) → REVEAL (capture gesture) → RESULT (4s) → IDLE

Activation: call game.start() from main loop (bound to G key).
Gesture reading happens only in REVEAL state — other states ignore gestures.
Results use GESTURE_TO_RPS mapping from core.gesture.
"""
import cv2
import numpy as np
import random
import time

from core.gesture import Gesture, GESTURE_TO_RPS

FONT = cv2.FONT_HERSHEY_SIMPLEX

CHOICES   = ["Rock", "Paper", "Scissors"]
BEATS     = {"Rock": "Scissors", "Paper": "Rock", "Scissors": "Paper"}
EMOJI_TXT = {"Rock": "ROCK  [fist]", "Paper": "PAPER  [open]", "Scissors": "SCISSORS  [V]"}

_RESULT_COLOR = {
    "Win":  (80, 220, 80),
    "Lose": (60, 60, 220),
    "Draw": (30, 165, 255),
}


class RPSGame:
    def __init__(self):
        self.score = {"Win": 0, "Lose": 0, "Draw": 0}
        self._state           = "IDLE"
        self._t0              = 0.0      # countdown / result start time
        self._player_choice   = None
        self._ai_choice       = None
        self._result          = None

    # ── Public ───────────────────────────────────────────────────────────────

    @property
    def active(self) -> bool:
        return self._state != "IDLE"

    def start(self):
        if self._state == "IDLE":
            self._state          = "COUNTDOWN"
            self._t0             = time.time()
            self._player_choice  = None
            self._ai_choice      = None
            self._result         = None

    def update(self, gesture: Gesture):
        now = time.time()

        if self._state == "COUNTDOWN":
            if now - self._t0 >= 3.5:
                self._state = "REVEAL"
                self._t0    = now

        elif self._state == "REVEAL":
            rps = GESTURE_TO_RPS.get(gesture)
            if rps:
                self._player_choice = rps
                self._ai_choice     = random.choice(CHOICES)
                ai, pl = self._ai_choice, self._player_choice
                if pl == ai:
                    self._result = "Draw"
                elif BEATS[pl] == ai:
                    self._result = "Win"
                else:
                    self._result = "Lose"
                self.score[self._result] += 1
                self._state = "RESULT"
                self._t0    = now
            elif now - self._t0 > 4.0:
                self._state = "IDLE"       # timeout — no valid gesture

        elif self._state == "RESULT":
            if now - self._t0 >= 4.5:
                self._state = "IDLE"

    def draw(self, frame):
        if self._state == "IDLE":
            return

        h, w = frame.shape[:2]
        now  = time.time()

        # ── Shared panel ──────────────────────────────────────────────────
        px1, py1 = w // 5, h // 5
        px2, py2 = 4 * w // 5, 4 * h // 5
        overlay  = frame.copy()
        cv2.rectangle(overlay, (px1, py1), (px2, py2), (8, 8, 28), -1)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

        if self._state == "COUNTDOWN":
            self._draw_countdown(frame, px1, py1, px2, py2, now)

        elif self._state == "REVEAL":
            self._draw_reveal(frame, px1, py1, px2, py2, now)

        elif self._state == "RESULT":
            self._draw_result(frame, px1, py1, px2, py2)

    # ── Drawing helpers ───────────────────────────────────────────────────────

    def _draw_countdown(self, frame, x1, y1, x2, y2, now):
        elapsed = now - self._t0
        cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 100, 255), 2)

        cv2.putText(frame, "ROCK  PAPER  SCISSORS",
                    (x1 + 20, y1 + 40), FONT, 0.72, (200, 200, 200), 2, cv2.LINE_AA)

        remaining = max(0, 3 - int(elapsed))
        pulse     = 1.0 - (elapsed % 1.0) * 0.4      # 1.0 → 0.6 pulse
        cx, cy    = (x1 + x2) // 2, (y1 + y2) // 2

        if remaining > 0:
            scale = 4.0 * pulse
            num   = str(remaining)
            (nw, nh), _ = cv2.getTextSize(num, FONT, scale, 5)
            cv2.putText(frame, num, (cx - nw // 2, cy + nh // 2),
                        FONT, scale, (100, 200, 255), 5, cv2.LINE_AA)
        else:
            cv2.putText(frame, "SHOW!", (cx - 70, cy + 18),
                        FONT, 1.8, (80, 220, 80), 3, cv2.LINE_AA)

        cv2.putText(frame, "Rock=Fist  Paper=Open  Scissors=V",
                    (x1 + 20, y2 - 18), FONT, 0.48, (150, 150, 150), 1, cv2.LINE_AA)

    def _draw_reveal(self, frame, x1, y1, x2, y2, now):
        cv2.rectangle(frame, (x1, y1), (x2, y2), (30, 165, 255), 2)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.putText(frame, "SHOW YOUR GESTURE!", (x1 + 20, cy - 10),
                    FONT, 0.85, (80, 220, 80), 2, cv2.LINE_AA)
        remaining = max(0, 4.0 - (now - self._t0))
        cv2.putText(frame, f"{remaining:.1f}s left",
                    (x1 + 20, cy + 38), FONT, 0.6, (160, 160, 160), 1, cv2.LINE_AA)

    def _draw_result(self, frame, x1, y1, x2, y2):
        rcolor = _RESULT_COLOR.get(self._result, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), rcolor, 3)
        cx = (x1 + x2) // 2
        my = (y1 + y2) // 2

        # Result headline
        cv2.putText(frame, self._result.upper() + "!",
                    (x1 + 30, y1 + 55), FONT, 2.0, rcolor, 4, cv2.LINE_AA)

        # Choices
        pl = EMOJI_TXT.get(self._player_choice, "?")
        ai = EMOJI_TXT.get(self._ai_choice, "?")
        cv2.putText(frame, f"You:  {pl}", (x1 + 30, my - 8),
                    FONT, 0.75, (220, 220, 220), 2, cv2.LINE_AA)
        cv2.putText(frame, f"AI:   {ai}", (x1 + 30, my + 40),
                    FONT, 0.75, (180, 120, 255), 2, cv2.LINE_AA)

        # Cumulative score
        sc = self.score
        cv2.putText(frame,
                    f"Score — W:{sc['Win']}  L:{sc['Lose']}  D:{sc['Draw']}",
                    (x1 + 30, y2 - 20), FONT, 0.55, (140, 140, 140), 1, cv2.LINE_AA)
