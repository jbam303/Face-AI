"""
main.py — Face AI entry point.

Two independent pipelines:
  ① Inference thread  → InsightFace (face detection + recognition + age/sex)
  ② Main thread       → MediaPipe Hands (gesture → painter / RPS game)

Controls:
  R     → Register new person (guided multi-pose flow)
  D     → Delete a person
  G     → Start Rock-Paper-Scissors game
  C     → Clear air-painter canvas
  L     → Export event log to CSV
  ESC   → Quit
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import cv2
import time
import threading

from config import CFG
from core.engine       import FaceEngine
from core.embeddings   import load_all, register, delete, list_persons
from core.recognizer   import recognize
from core.hand_engine  import HandEngine
from core.gesture      import Gesture, classify as classify_gesture
from sources.camera    import CameraSource
from sources.logger    import log_event, export_csv
from ui.hud            import HUD, draw_face_box
from ui.registration   import RegistrationFlow
from ui.painter        import AirPainter
from ui.rps_game       import RPSGame

UNKNOWN  = "UNKNOWN"
COOLDOWN = CFG["alerts"]["unknown_cooldown_seconds"]


# ── Shared inference state ────────────────────────────────────────────────────

class InferenceState:
    def __init__(self):
        self._lock          = threading.Lock()
        self._pending_frame = None
        self._results       = []

    def push_frame(self, frame):
        with self._lock:
            self._pending_frame = frame.copy()

    def pop_frame(self):
        with self._lock:
            f = self._pending_frame
            self._pending_frame = None
            return f

    def set_results(self, results):
        with self._lock:
            self._results = results

    def get_results(self):
        with self._lock:
            return list(self._results)


def inference_worker(state, engine, db_ref, db_lock,
                     last_alert_ref, hud, stop_event):
    while not stop_event.is_set():
        frame = state.pop_frame()
        if frame is None:
            time.sleep(0.005)
            continue

        faces = engine.get_faces(frame)
        with db_lock:
            db = list(db_ref[0])

        results = []
        for face in faces:
            name, score = recognize(face.embedding, db)
            age = getattr(face, "age", None)
            sex = getattr(face, "sex", None)
            if age is not None:
                age = int(round(age))
            results.append((face.bbox, name, score, age, sex))

            hud.set_last_detection(name, score, age, sex)

            if name == UNKNOWN:
                now = time.time()
                if now - last_alert_ref[0] > COOLDOWN:
                    hud.set_alert()
                    log_event(UNKNOWN, score, "UNKNOWN", frame)
                    last_alert_ref[0] = now
            else:
                log_event(name, score, "KNOWN")

        state.set_results(results)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("[Face AI] Loading face model...")
    engine      = FaceEngine()
    hud         = HUD()
    reg_flow    = RegistrationFlow()

    print("[Face AI] Loading hand model...")
    hand_engine = HandEngine()
    painter     = None      # initialized after first frame (needs shape)
    rps_game    = RPSGame()

    db_ref         = [load_all()]
    db_lock        = threading.Lock()
    persons        = list_persons()
    last_alert_ref = [0.0]
    status         = "IDLE"

    cam_cfg      = CFG.get("camera", {})
    _flip_frame  = cam_cfg.get("flip", True)   # default True: correct mirror

    delete_mode  = False
    delete_chars = []

    inf_state  = InferenceState()
    stop_event = threading.Event()
    worker     = threading.Thread(
        target=inference_worker,
        args=(inf_state, engine, db_ref, db_lock, last_alert_ref, hud, stop_event),
        daemon=True, name="inference-worker",
    )

    print("[Face AI] Starting camera...")
    with CameraSource() as cam:
        worker.start()
        print("[Face AI] Running — R:register  G:game  C:clear  ESC:quit")

        while True:
            ret, frame = cam.read()
            if not ret:
                print("[Face AI] Camera read failed.")
                break

            # ── Correct mirror effect ─────────────────────────────────────────
            if _flip_frame:
                frame = cv2.flip(frame, 1)   # 1 = horizontal flip

            hud.tick()

            # ── Lazy-init painter (needs frame shape) ─────────────────────
            if painter is None:
                painter = AirPainter(frame.shape)

            # ── Hand processing (main thread, ~5ms) ───────────────────────
            hand_results = hand_engine.process(frame)
            gestures     = [
                classify_gesture(h.landmarks, h.handedness)
                for h in hand_results
            ]

            # Route gestures: RPS takes priority when active (use first hand)
            if rps_game.active:
                g0 = gestures[0] if gestures else Gesture.IDLE
                rps_game.update(g0)
            elif not reg_flow.active and not delete_mode:
                painter.update(hand_results, gestures)

            # ── Face inference (async) ────────────────────────────────────
            if not reg_flow.active:
                inf_state.push_frame(frame)

            results = inf_state.get_results()

            # ── Determine status ──────────────────────────────────────────
            if reg_flow.active:
                status = "REGISTERING"
            elif rps_game.active:
                status = "GAME"
            elif results:
                status = "DETECTING"
            else:
                status = "IDLE"

            # ── Draw face boxes ───────────────────────────────────────────
            for bbox, name, score, age, sex in results:
                draw_face_box(frame, bbox, name, score, age, sex)

            # ── Painter: composite + UI ───────────────────────────────────
            if not rps_game.active:
                painter.composite(frame)
                painter.draw_ui(frame, hand_results, gestures)

            # ── RPS game overlay ──────────────────────────────────────────
            rps_game.draw(frame)

            # ── Registration flow ─────────────────────────────────────────
            if reg_flow.active:
                reg_faces = engine.get_faces(frame)
                reg_flow.update(reg_faces)
                reg_flow.draw(frame)

            # ── Delete mode overlay ───────────────────────────────────────
            if delete_mode:
                h_f, w_f = frame.shape[:2]
                cv2.putText(frame, "Delete: " + "".join(delete_chars) + "|",
                            (20, h_f - 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (60, 60, 220), 2, cv2.LINE_AA)
                cv2.putText(frame, "ENTER confirm  ESC cancel",
                            (20, h_f - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.38, (160, 160, 160), 1)

            # ── Gesture label (top-left, always visible) ──────────────────
            for i, (h, g) in enumerate(zip(hand_results, gestures)):
                if not reg_flow.active:
                    cv2.putText(frame, f"H{i+1}: {g.value.upper()}",
                                (14, 26 + i * 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (200, 200, 200), 1, cv2.LINE_AA)

            # ── HUD ───────────────────────────────────────────────────────
            hud.draw(frame, persons, status)

            cv2.imshow("Face AI", frame)
            key = cv2.waitKey(1) & 0xFF

            # ── Key handling ──────────────────────────────────────────────

            # Registration flow
            if reg_flow.active:
                if reg_flow._state == "CONFIRMING":
                    if key == 13:
                        name, embs = reg_flow.confirm()
                        register(name, embs)
                        log_event(name, 1.0, "REGISTERED")
                        with db_lock:
                            db_ref[0] = load_all()
                        persons = list_persons()
                        inf_state.set_results([])
                        print(f"[Face AI] Registered: {name}")
                    elif key == 27:
                        reg_flow.cancel()
                else:
                    reg_flow.handle_key(key)
                continue

            # Delete mode
            if delete_mode:
                if key == 13:
                    name = "".join(delete_chars).strip()
                    if delete(name):
                        log_event(name, 0.0, "DELETED")
                        with db_lock:
                            db_ref[0] = load_all()
                        persons = list_persons()
                        inf_state.set_results([])
                        print(f"[Face AI] Deleted: {name}")
                    else:
                        print(f"[Face AI] Not found: {name}")
                    delete_mode  = False
                    delete_chars = []
                elif key == 27:
                    delete_mode  = False
                    delete_chars = []
                elif key == 8 and delete_chars:
                    delete_chars.pop()
                elif 32 <= key <= 126:
                    delete_chars.append(chr(key))
                continue

            # Normal mode
            if   key == ord("r"):  reg_flow.start()
            elif key == ord("d"):  delete_mode = True; delete_chars = []
            elif key == ord("g"):  rps_game.start()
            elif key == ord("c"):  painter.clear() if painter else None
            elif key == ord("l"):
                path = export_csv()
                print(f"[Face AI] CSV exported: {path}")
            elif key == 27:
                break

    stop_event.set()
    worker.join(timeout=2)
    hand_engine.close()
    cv2.destroyAllWindows()
    print("[Face AI] Bye.")


if __name__ == "__main__":
    main()
