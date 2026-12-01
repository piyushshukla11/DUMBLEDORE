from __future__ import annotations

import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from pydantic import BaseModel

from dumbledore.safety.redaction import redact_secrets

MAX_TEXT = 500

_SCHEMA = """
CREATE TABLE IF NOT EXISTS commitments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    text TEXT NOT NULL,
    due_ts REAL,
    status TEXT NOT NULL DEFAULT 'open',
    source TEXT NOT NULL DEFAULT 'manual',
    notified_at REAL
);
CREATE INDEX IF NOT EXISTS commitments_due ON commitments (status, due_ts);
"""


class Commitment(BaseModel):
    id: int
    created_at: float
    text: str
    due_ts: float | None
    status: str
    source: str
    notified_at: float | None


class CommitmentStore:
    def __init__(self, data_dir: Path) -> None:
        self.db_path = Path(data_dir) / "commitments.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(self.db_path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        os.chmod(self.db_path, 0o600)
        with closing(self._connect()) as conn:
            conn.executescript(_SCHEMA)
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def add(
        self, text: str, due_ts: float | None = None, source: str = "manual"
    ) -> tuple[int, bool]:
        """Save a commitment. Returns (id, created); duplicates are not added."""
        clean = " ".join(redact_secrets(text).split())[:MAX_TEXT]
        if not clean:
            raise ValueError("A reminder needs some text")
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT id FROM commitments WHERE status = 'open' AND lower(text) = ?"
                " AND due_ts IS ?",
                (clean.lower(), due_ts),
            ).fetchone()
            if row:
                return int(row["id"]), False
            cur = conn.execute(
                "INSERT INTO commitments (created_at, text, due_ts, source)"
                " VALUES (?,?,?,?)",
                (time.time(), clean, due_ts, source),
            )
            conn.commit()
            return int(cur.lastrowid or 0), True

    def get(self, commitment_id: int) -> Commitment | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM commitments WHERE id = ?", (commitment_id,)
            ).fetchone()
        return Commitment(**dict(row)) if row else None

    def list(
        self, *, include_closed: bool = False, limit: int = 100
    ) -> list[Commitment]:
        where = "" if include_closed else "WHERE status = 'open'"
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT * FROM commitments {where}"
                " ORDER BY due_ts IS NULL, due_ts, id LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        return [Commitment(**dict(r)) for r in rows]

    def due(self, now: float) -> list[Commitment]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM commitments WHERE status = 'open' AND due_ts <= ?"
                " AND notified_at IS NULL ORDER BY due_ts",
                (now,),
            ).fetchall()
        return [Commitment(**dict(r)) for r in rows]

    def _set(self, commitment_id: int, sql: str, params: tuple[object, ...]) -> bool:
        with closing(self._connect()) as conn:
            cur = conn.execute(sql, (*params, commitment_id))
            conn.commit()
            return cur.rowcount == 1

    def mark_notified(self, commitment_id: int, now: float) -> bool:
        return self._set(
            commitment_id,
            "UPDATE commitments SET notified_at = ? WHERE id = ? AND status = 'open'",
            (now,),
        )

    def complete(self, commitment_id: int) -> bool:
        return self._set(
            commitment_id,
            "UPDATE commitments SET status = 'done' WHERE id = ? AND status = 'open'",
            (),
        )

    def dismiss(self, commitment_id: int) -> bool:
        return self._set(
            commitment_id,
            "UPDATE commitments SET status = 'dismissed' WHERE id = ?"
            " AND status = 'open'",
            (),
        )

    def snooze(self, commitment_id: int, new_due_ts: float) -> bool:
        return self._set(
            commitment_id,
            "UPDATE commitments SET due_ts = ?, notified_at = NULL WHERE id = ?"
            " AND status = 'open'",
            (new_due_ts,),
        )
