"""
core/embeddings.py — Persistent storage for face embeddings.

Strategy:
  - SQLite stores metadata: person name, number of embeddings, timestamps.
  - .npy files store the actual embedding vectors (one file per person,
    shape: [N, 512] where N = number of captured embeddings).

This allows multiple embeddings per person for better accuracy across
different angles and lighting conditions.
"""
import os
import sqlite3
import numpy as np
from datetime import datetime
from config import CFG

_DIR = CFG["paths"]["embeddings_dir"]
_DB_PATH = os.path.join(_DIR, "embeddings.db")


def _get_conn() -> sqlite3.Connection:
    os.makedirs(_DIR, exist_ok=True)
    conn = sqlite3.connect(_DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS persons (
            name        TEXT PRIMARY KEY,
            count       INTEGER DEFAULT 0,
            created_at  TEXT,
            updated_at  TEXT
        )
    """)
    conn.commit()
    return conn


def _npy_path(name: str) -> str:
    return os.path.join(_DIR, f"{name}.npy")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def list_persons() -> list[dict]:
    """Return all registered persons with metadata."""
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT name, count, created_at, updated_at FROM persons ORDER BY name"
        ).fetchall()
    return [
        {"name": r[0], "count": r[1], "created_at": r[2], "updated_at": r[3]}
        for r in rows
    ]


def load_all() -> list[tuple[str, np.ndarray]]:
    """
    Load all embeddings into memory.
    Returns [(name, embeddings_array), ...] where embeddings_array shape is [N, 512].
    """
    persons = list_persons()
    db = []
    for p in persons:
        path = _npy_path(p["name"])
        if os.path.exists(path):
            embs = np.load(path)
            db.append((p["name"], embs))
    return db


def register(name: str, embeddings: list[np.ndarray]) -> None:
    """
    Register or update a person with one or more embeddings.
    If the person already exists, new embeddings are appended (up to max).
    """
    max_count = CFG["recognition"]["max_embeddings_per_person"]
    path = _npy_path(name)
    now = datetime.now().isoformat()

    if os.path.exists(path):
        existing = np.load(path)
        combined = np.vstack([existing, embeddings])
        # Keep the most recent max_count embeddings
        combined = combined[-max_count:]
    else:
        combined = np.array(embeddings)

    np.save(path, combined)

    with _get_conn() as conn:
        row = conn.execute(
            "SELECT name FROM persons WHERE name = ?", (name,)
        ).fetchone()
        if row:
            conn.execute(
                "UPDATE persons SET count = ?, updated_at = ? WHERE name = ?",
                (len(combined), now, name)
            )
        else:
            conn.execute(
                "INSERT INTO persons (name, count, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (name, len(combined), now, now)
            )
        conn.commit()


def delete(name: str) -> bool:
    """Delete a person and all their embeddings. Returns True if found."""
    path = _npy_path(name)
    found = False
    if os.path.exists(path):
        os.remove(path)
        found = True
    with _get_conn() as conn:
        conn.execute("DELETE FROM persons WHERE name = ?", (name,))
        conn.commit()
    return found
