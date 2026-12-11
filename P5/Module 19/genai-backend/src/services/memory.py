# src/services/memory.py - interaction logging (19.7)
import sqlite3
import time

from src import config


# Logging interactions in the background (non-blocking)
def log_to_db(session_id: str, query: str, response: str, tokens: int, latency_ms: float):
    """Write interaction log to SQLite. Runs in a thread pool, non-blocking."""
    conn = sqlite3.connect(config.INTERACTIONS_DB)  # book: "/tmp/interactions.db"
    conn.execute("CREATE TABLE IF NOT EXISTS logs (session_id TEXT, query TEXT, response TEXT, tokens INT, latency_ms REAL, ts REAL)")
    conn.execute(
        "INSERT INTO logs VALUES (?,?,?,?,?,?)",
        (session_id, query, response[:500], tokens, latency_ms, time.time())
    )
    conn.commit()
    conn.close()

# Usage in any endpoint:
# background_tasks.add_task(log_to_db, session_id, query, answer, tokens, latency)
