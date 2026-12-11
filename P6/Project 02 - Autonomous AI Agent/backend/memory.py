# backend/memory.py - SQLite session persistence (listed in the book's structure; code not printed)
import json
import os
import sqlite3
import threading
import time
from pathlib import Path

DB_PATH = os.getenv("AGENT_DB_PATH", "data/sessions.db")
_lock = threading.Lock()


def _connect() -> sqlite3.Connection:
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS notes (
               id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, title TEXT,
               content TEXT, created_at REAL)"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS interactions (
               id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, query TEXT, answer TEXT,
               tool_calls TEXT, iterations INTEGER, latency_ms REAL, created_at REAL)"""
    )
    return conn


def save_note(session_id: str, title: str, content: str) -> None:
    with _lock, _connect() as conn:
        conn.execute(
            "INSERT INTO notes (session_id, title, content, created_at) VALUES (?,?,?,?)",
            (session_id, title, content, time.time()),
        )


def get_notes(session_id: str) -> list[dict]:
    with _lock, _connect() as conn:
        rows = conn.execute(
            "SELECT title, content FROM notes WHERE session_id=? ORDER BY id", (session_id,)
        ).fetchall()
    return [{"title": t, "content": c} for t, c in rows]


def log_interaction(session_id: str, query: str, answer: str, tool_calls: list[dict],
                    iterations: int, latency_ms: float) -> None:
    """Called from a FastAPI BackgroundTask so logging never delays the response."""
    with _lock, _connect() as conn:
        conn.execute(
            "INSERT INTO interactions (session_id, query, answer, tool_calls, iterations, latency_ms, created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            (session_id, query, answer, json.dumps(tool_calls), iterations, latency_ms, time.time()),
        )


def get_history(session_id: str, limit: int = 50) -> list[dict]:
    with _lock, _connect() as conn:
        rows = conn.execute(
            "SELECT query, answer, tool_calls, iterations, latency_ms, created_at FROM interactions "
            "WHERE session_id=? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
    return [
        {"query": q, "answer": a, "tool_calls": json.loads(t), "iterations": i, "latency_ms": l, "created_at": c}
        for q, a, t, i, l, c in reversed(rows)
    ]
