"""
core/recognizer.py — Face recognition logic.

Given an embedding and the in-memory DB, returns the best match name and score.
Uses cosine similarity averaged across all embeddings for a given person.
"""
import numpy as np
from config import CFG

THRESHOLD = CFG["recognition"]["threshold"]
UNKNOWN = "UNKNOWN"


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """L2-normalized cosine similarity between two vectors."""
    a = a / (np.linalg.norm(a) + 1e-8)
    b = b / (np.linalg.norm(b) + 1e-8)
    return float(np.dot(a, b))


def recognize(
    embedding: np.ndarray,
    db: list[tuple[str, np.ndarray]],
    threshold: float = THRESHOLD,
) -> tuple[str, float]:
    """
    Match an embedding against the database.

    For each person, compute cosine similarity against ALL their stored
    embeddings and take the maximum score (best-match strategy).

    Returns:
        (name, score) — name is UNKNOWN if best score < threshold.
    """
    best_name = UNKNOWN
    best_score = -1.0

    for name, person_embeddings in db:
        # person_embeddings shape: [N, 512]
        scores = [_cosine(embedding, e) for e in person_embeddings]
        score = max(scores)
        if score > best_score:
            best_score = score
            best_name = name

    if best_score < threshold:
        return UNKNOWN, best_score

    return best_name, best_score
