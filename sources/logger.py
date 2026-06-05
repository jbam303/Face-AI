"""
io/logger.py — Persistent event logging.

Stores detection events in SQLite and optionally saves screenshots of unknowns.
Exports to CSV on demand.
"""
import os
import csv
import sqlite3
import cv2
from datetime import datetime
from config import CFG

_DB_PATH = os.path.join(CFG["paths"]["logs_dir"], "events.db")
_UNKNOWN_DIR = CFG["paths"]["unknown_dir"]
_SAVE_UNKNOWN = CFG["alerts"]["save_unknown_screenshot"]


def _get_conn() -> sqlite3.Connection:
    os.makedirs(CFG["paths"]["logs_dir"], exist_ok=True)
    conn = sqlite3.connect(_DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp   TEXT,
            name        TEXT,
            score       REAL,
            event_type  TEXT
        )
    """)
    conn.commit()
    return conn


def log_event(name: str, score: float, event_type: str, frame=None) -> None:
    """
    event_type: KNOWN | UNKNOWN | REGISTERED | DELETED
    frame: optional BGR frame, saved as screenshot for UNKNOWN events.
    """
    now = datetime.now().isoformat()
    with _get_conn() as conn:
        conn.execute(
            "INSERT INTO events (timestamp, name, score, event_type) VALUES (?, ?, ?, ?)",
            (now, name, score, event_type)
        )
        conn.commit()

    if event_type == "UNKNOWN" and _SAVE_UNKNOWN and frame is not None:
        os.makedirs(_UNKNOWN_DIR, exist_ok=True)
        filename = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".jpg"
        cv2.imwrite(os.path.join(_UNKNOWN_DIR, filename), frame)


def export_csv(output_path: str | None = None) -> str:
    """Export all events to CSV. Returns the path written."""
    if output_path is None:
        output_path = os.path.join(
            CFG["paths"]["logs_dir"],
            f"export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        )
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT timestamp, name, score, event_type FROM events ORDER BY id"
        ).fetchall()
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "name", "score", "event_type"])
        writer.writerows(rows)
    return output_path


def get_recent_events(limit: int = 20) -> list[dict]:
    """Return the most recent N events for the HUD."""
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT timestamp, name, score, event_type FROM events ORDER BY id DESC LIMIT ?",
            (limit,)
        ).fetchall()
    return [
        {"timestamp": r[0], "name": r[1], "score": r[2], "event_type": r[3]}
        for r in rows
    ]
