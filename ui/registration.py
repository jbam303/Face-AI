"""
ui/registration.py — Guided multi-pose face registration flow.

State machine:
  IDLE → WAITING_POSE_1 → WAITING_POSE_2 → WAITING_POSE_3
       → ENTERING_NAME → CONFIRMING → DONE / CANCELLED

Usage:
    reg = RegistrationFlow()
    reg.start()                          # trigger from main loop

    # Each frame:
    action, embeddings = reg.update(frame, faces)

    # Draw overlay:
    reg.draw(frame)
"""
import cv2
import numpy as np
import time

FONT = cv2.FONT_HERSHEY_SIMPLEX
C_WHITE  = (240, 240, 240)
C_GREEN  = (80, 220, 80)
C_ORANGE = (30, 165, 255)
C_RED    = (60, 60, 220)
C_DARK   = (18, 18, 28)


class RegistrationFlow:
    POSES = [
        "Look straight at the camera",
        "Tilt slightly to the LEFT",
        "Tilt slightly to the RIGHT",
    ]

    def __init__(self):
        self._state: str = "IDLE"
        self._embeddings: list[np.ndarray] = []
        self._name: str = ""
        self._message: str = ""
        self._start_time: float = 0.0
        self._capture_delay: float = 1.5
        self._pose_captured_at: float = 0.0
        self._pose_index: int = 0
        self._name_chars: list[str] = []
        self._multi_face_warning: bool = False

    # ── Public interface ─────────────────────────────────────────────────────

    @property
    def active(self) -> bool:
        return self._state != "IDLE"

    def start(self):
        self._state = "WAITING_POSE_1"
        self._embeddings = []
        self._name_chars = []
        self._name = ""
        self._pose_index = 0
        self._pose_captured_at = time.time() + self._capture_delay

    def cancel(self):
        self._state = "IDLE"
        self._embeddings = []

    def handle_key(self, key: int) -> tuple[str | None, list[np.ndarray] | None]:
        """
        Process keyboard input during ENTERING_NAME state.
        Returns ("done", name_chars) when Enter is pressed.
        """
        if self._state != "ENTERING_NAME":
            return None, None

        if key == 13:  # Enter → confirm name
            self._name = "".join(self._name_chars).strip()
            if self._name:
                self._state = "CONFIRMING"
            return None, None

        if key == 27:  # ESC → cancel
            self.cancel()
            return "cancelled", None

        if key == 8 and self._name_chars:  # Backspace
            self._name_chars.pop()
            return None, None

        if 32 <= key <= 126:  # Printable ASCII
            if len(self._name_chars) < 24:
                self._name_chars.append(chr(key))
            return None, None

        return None, None

    def confirm(self) -> tuple[str, list[np.ndarray]]:
        """Call when user presses Enter at CONFIRMING state."""
        name = self._name
        embs = list(self._embeddings)
        self._state = "IDLE"
        return name, embs

    def update(self, faces: list) -> bool:
        """
        Advance the state machine. Call once per frame.
        Returns True when a pose embedding was captured this frame.

        SAFETY: if multiple faces are detected, reset the countdown and
        show a warning — we refuse to capture to avoid mixing embeddings.
        """
        if self._state == "IDLE" or self._state in ("ENTERING_NAME", "CONFIRMING"):
            return False

        now = time.time()

        pose_states = ["WAITING_POSE_1", "WAITING_POSE_2", "WAITING_POSE_3"]
        idx = pose_states.index(self._state) if self._state in pose_states else -1
        if idx < 0:
            return False

        # No face at all — reset countdown
        if not faces:
            self._pose_captured_at = now + self._capture_delay
            self._multi_face_warning = False
            return False

        # Multiple faces — refuse to capture, reset countdown
        if len(faces) > 1:
            self._pose_captured_at = now + self._capture_delay
            self._multi_face_warning = True
            return False

        self._multi_face_warning = False

        if now < self._pose_captured_at:
            return False

        # Single face confirmed — capture its embedding
        self._embeddings.append(faces[0].embedding)

        if idx + 1 >= len(pose_states):
            self._state = "ENTERING_NAME"
        else:
            self._state = pose_states[idx + 1]
            self._pose_captured_at = now + self._capture_delay

        return True

    def draw(self, frame):
        """Render registration overlay onto frame."""
        if self._state == "IDLE":
            return

        h, w = frame.shape[:2]
        panel_h = 160
        panel_y = h // 2 - panel_h // 2

        # Background panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (40, panel_y), (w - 320, panel_y + panel_h), C_DARK, -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        cv2.rectangle(frame, (40, panel_y), (w - 320, panel_y + panel_h), C_ORANGE, 2)

        cy = panel_y + 30
        cv2.putText(frame, "REGISTERING NEW PERSON", (60, cy),
                    FONT, 0.65, C_ORANGE, 2, cv2.LINE_AA)
        cy += 32

        pose_states = ["WAITING_POSE_1", "WAITING_POSE_2", "WAITING_POSE_3"]
        total = len(pose_states)
        done = len(self._embeddings)

        if self._state in pose_states:
            idx = pose_states.index(self._state)
            instruction = self.POSES[idx]
            cv2.putText(frame, instruction, (60, cy), FONT, 0.55, C_WHITE, 1, cv2.LINE_AA)
            cy += 28

            # Progress bar
            bar_x, bar_y, bar_w, bar_h = 60, cy, w - 420, 14
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
            fill_w = int(bar_w * (done / total))
            if fill_w > 0:
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), C_GREEN, -1)
            cv2.putText(frame, f"{done}/{total}", (bar_x + bar_w + 8, bar_y + 12),
                        FONT, 0.42, C_GRAY if True else C_WHITE, 1, cv2.LINE_AA)
            cy += 28

            # Countdown
            remaining = max(0, self._pose_captured_at - time.time())
            if getattr(self, '_multi_face_warning', False):
                countdown_label = "⚠ Only ONE person in frame!"
                cv2.putText(frame, countdown_label, (60, cy), FONT, 0.55, C_RED, 2, cv2.LINE_AA)
            elif remaining > 0:
                countdown_label = f"Hold still... {remaining:.1f}s"
                cv2.putText(frame, countdown_label, (60, cy), FONT, 0.48, C_ORANGE, 1, cv2.LINE_AA)
            else:
                cv2.putText(frame, "Capturing...", (60, cy), FONT, 0.48, C_GREEN, 1, cv2.LINE_AA)

        elif self._state == "ENTERING_NAME":
            cv2.putText(frame, "Type name and press ENTER:", (60, cy),
                        FONT, 0.55, C_WHITE, 1, cv2.LINE_AA)
            cy += 28
            name_display = "".join(self._name_chars) + "|"
            cv2.putText(frame, name_display, (60, cy), FONT, 0.65, C_GREEN, 2, cv2.LINE_AA)
            cy += 30
            cv2.putText(frame, "ESC to cancel", (60, cy), FONT, 0.42, C_RED, 1, cv2.LINE_AA)

        elif self._state == "CONFIRMING":
            cv2.putText(frame, f"Register as: \"{self._name}\"?", (60, cy),
                        FONT, 0.6, C_GREEN, 2, cv2.LINE_AA)
            cy += 28
            cv2.putText(frame, "ENTER = confirm   ESC = cancel", (60, cy),
                        FONT, 0.48, C_ORANGE, 1, cv2.LINE_AA)


# Missing color reference fix
C_GRAY = (140, 140, 140)
