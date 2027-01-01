"""SQLite storage for triaged tickets (stdlib sqlite3 only)."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .schema import ClassificationResult

_DEFAULT_DB = Path(__file__).resolve().parent.parent / "triageai.db"


def db_path() -> Path:
    return Path(os.getenv("TRIAGEAI_DB_PATH", str(_DEFAULT_DB)))


def _connect() -> sqlite3.Connection:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def init_db() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                customer_name TEXT,
                category TEXT NOT NULL,
                urgency TEXT NOT NULL,
                urgency_reason TEXT NOT NULL,
                evidence TEXT NOT NULL,
                confidence REAL NOT NULL,
                human_review INTEGER NOT NULL,
                human_review_reasons TEXT NOT NULL,
                draft_reply TEXT NOT NULL,
                final_reply TEXT,
                mode TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending_approval',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )


def _row_to_dict(row: sqlite3.Row) -> dict:
    data = dict(row)
    data["evidence"] = json.loads(data["evidence"])
    data["human_review_reasons"] = json.loads(data["human_review_reasons"])
    data["human_review"] = bool(data["human_review"])
    return data


def create_ticket(text: str, customer_name: Optional[str],
                  result: ClassificationResult) -> dict:
    init_db()
    now = _now()
    with _connect() as conn:
        cursor = conn.execute(
            """
            INSERT INTO tickets (text, customer_name, category, urgency,
                urgency_reason, evidence, confidence, human_review,
                human_review_reasons, draft_reply, final_reply, mode,
                status, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?,
                    'pending_approval', ?, ?)
            """,
            (
                text, customer_name, result.category.value,
                result.urgency.value, result.urgency_reason,
                json.dumps(result.evidence), result.confidence,
                int(result.human_review),
                json.dumps(result.human_review_reasons),
                result.draft_reply, result.mode, now, now,
            ),
        )
        ticket_id = cursor.lastrowid
    ticket = get_ticket(ticket_id)
    assert ticket is not None
    return ticket


def list_tickets(status: Optional[str] = None, limit: int = 100) -> list[dict]:
    init_db()
    query = "SELECT * FROM tickets"
    params: list = []
    if status:
        query += " WHERE status = ?"
        params.append(status)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    with _connect() as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_dict(row) for row in rows]


def get_ticket(ticket_id: int) -> Optional[dict]:
    init_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM tickets WHERE id = ?", (ticket_id,)
        ).fetchone()
    return _row_to_dict(row) if row else None


def update_status(ticket_id: int, status: str,
                  final_reply: Optional[str] = None) -> Optional[dict]:
    init_db()
    with _connect() as conn:
        conn.execute(
            "UPDATE tickets SET status = ?, final_reply = ?, "
            "updated_at = ? WHERE id = ?",
            (status, final_reply, _now(), ticket_id),
        )
    return get_ticket(ticket_id)
