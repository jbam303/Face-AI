"""
core/engine.py — InsightFace wrapper.
Single responsibility: load the model and run inference on a frame.

Models loaded from buffalo_s:
  - det_500m       → face detection
  - w600k_mbf      → recognition embeddings
  - genderage      → age + sex estimation (free, same forward pass)

Landmark models (1k3d68, 2d106det) are excluded via allowed_modules
to reduce latency — we don't use landmarks.
"""
from insightface.app import FaceAnalysis
from config import CFG

# Only load the models we actually use
_ALLOWED = ["detection", "recognition", "genderage"]


class FaceEngine:
    def __init__(self):
        det_size = tuple(CFG["detection"]["det_size"])
        self._app = FaceAnalysis(
            name=CFG["model"],
            allowed_modules=_ALLOWED,
        )
        self._app.prepare(ctx_id=0, det_size=det_size)

    def get_faces(self, frame):
        """
        Run face detection + embedding + age/sex on a BGR frame.
        Each face object has: .bbox, .embedding, .age, .sex ('M'/'F')
        """
        return self._app.get(frame)
