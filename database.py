"""
database.py
─────────────────────────────────────────────────────────
Database SQLite untuk Chatbot 4 Pilar Kebangsaan
Tabel:
  - chat_history   : riwayat percakapan semua sesi
  - feedback       : rating & komentar user per pesan
  - sessions       : info per sesi chat
─────────────────────────────────────────────────────────
"""

import sqlite3
import json
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).parent / 'data' / 'chatbot.db'


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db():
    with get_conn() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS sessions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id  TEXT UNIQUE NOT NULL,
            started_at  TEXT NOT NULL,
            ended_at    TEXT,
            total_msg   INTEGER DEFAULT 0,
            username    TEXT DEFAULT 'Anonim'
        );

        CREATE TABLE IF NOT EXISTS chat_history (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id      TEXT NOT NULL,
            timestamp       TEXT NOT NULL,
            role            TEXT NOT NULL CHECK(role IN ('user','bot')),
            message         TEXT NOT NULL,
            pilar           TEXT,
            kategori        TEXT,
            confidence      TEXT,
            score           REAL,
            matched_q       TEXT,
            pilar_detected  TEXT,
            query_proc      TEXT,
            FOREIGN KEY (session_id) REFERENCES sessions(session_id)
        );

        CREATE TABLE IF NOT EXISTS feedback (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id     INTEGER NOT NULL,
            session_id  TEXT NOT NULL,
            timestamp   TEXT NOT NULL,
            rating      INTEGER CHECK(rating BETWEEN 1 AND 5),
            komentar    TEXT,
            FOREIGN KEY (chat_id) REFERENCES chat_history(id)
        );

        CREATE INDEX IF NOT EXISTS idx_chat_session ON chat_history(session_id);
        CREATE INDEX IF NOT EXISTS idx_chat_pilar   ON chat_history(pilar);
        CREATE INDEX IF NOT EXISTS idx_chat_ts      ON chat_history(timestamp);
        """)


# ── Sessions ──────────────────────────────────────────────────────────────────

def create_session(session_id: str, username: str = 'Anonim'):
    with get_conn() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO sessions (session_id, started_at, username) VALUES (?,?,?)",
            (session_id, _now(), username)
        )


def end_session(session_id: str):
    with get_conn() as conn:
        conn.execute(
            "UPDATE sessions SET ended_at=?, total_msg=("
            "  SELECT COUNT(*) FROM chat_history WHERE session_id=? AND role='user'"
            ") WHERE session_id=?",
            (_now(), session_id, session_id)
        )


# ── Chat history ──────────────────────────────────────────────────────────────

def save_message(session_id: str, role: str, message: str,
                 pilar: str = None, kategori: str = None,
                 confidence: str = None, score: float = None,
                 matched_q: str = None, pilar_detected: str = None,
                 query_proc: str = None) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            """INSERT INTO chat_history
               (session_id, timestamp, role, message, pilar, kategori,
                confidence, score, matched_q, pilar_detected, query_proc)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (session_id, _now(), role, message, pilar, kategori,
             confidence, score, matched_q, pilar_detected, query_proc)
        )
        return cur.lastrowid


def get_history(session_id: str) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM chat_history WHERE session_id=? ORDER BY id",
            (session_id,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_all_sessions() -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM sessions ORDER BY started_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


# ── Feedback ──────────────────────────────────────────────────────────────────

def save_feedback(chat_id: int, session_id: str, rating: int, komentar: str = ''):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO feedback (chat_id, session_id, timestamp, rating, komentar)"
            " VALUES (?,?,?,?,?)",
            (chat_id, session_id, _now(), rating, komentar)
        )


# ── Analytics ─────────────────────────────────────────────────────────────────

def analytics_summary() -> dict:
    with get_conn() as conn:
        total_msg = conn.execute(
            "SELECT COUNT(*) FROM chat_history WHERE role='user'"
        ).fetchone()[0]

        total_sessions = conn.execute(
            "SELECT COUNT(*) FROM sessions"
        ).fetchone()[0]

        avg_score = conn.execute(
            "SELECT AVG(score) FROM chat_history WHERE role='bot' AND score IS NOT NULL"
        ).fetchone()[0] or 0.0

        avg_rating = conn.execute(
            "SELECT AVG(rating) FROM feedback"
        ).fetchone()[0] or 0.0

        pilar_dist = conn.execute(
            "SELECT pilar, COUNT(*) as cnt FROM chat_history"
            " WHERE role='bot' AND pilar IS NOT NULL AND pilar != '-'"
            " GROUP BY pilar ORDER BY cnt DESC"
        ).fetchall()

        conf_dist = conn.execute(
            "SELECT confidence, COUNT(*) as cnt FROM chat_history"
            " WHERE role='bot' AND confidence IS NOT NULL"
            " GROUP BY confidence"
        ).fetchall()

        daily = conn.execute(
            "SELECT DATE(timestamp) as hari, COUNT(*) as cnt"
            " FROM chat_history WHERE role='user'"
            " GROUP BY hari ORDER BY hari DESC LIMIT 14"
        ).fetchall()

        top_pilar_q = conn.execute(
            "SELECT pilar, COUNT(*) as cnt FROM chat_history"
            " WHERE role='user' AND pilar IS NOT NULL"
            " GROUP BY pilar ORDER BY cnt DESC"
        ).fetchall()

    return {
        'total_pesan'   : total_msg,
        'total_sesi'    : total_sessions,
        'avg_score'     : round(avg_score, 4),
        'avg_rating'    : round(avg_rating, 2),
        'pilar_dist'    : [dict(r) for r in pilar_dist],
        'conf_dist'     : [dict(r) for r in conf_dist],
        'daily'         : [dict(r) for r in daily],
        'top_pilar_q'   : [dict(r) for r in top_pilar_q],
    }


def get_feedback_list() -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT f.*, c.message as pertanyaan, c.pilar
               FROM feedback f
               JOIN chat_history c ON f.chat_id = c.id - 1
               ORDER BY f.timestamp DESC LIMIT 100"""
        ).fetchall()
    return [dict(r) for r in rows]


def get_recent_chats(limit: int = 50) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM chat_history ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _now() -> str:
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')
