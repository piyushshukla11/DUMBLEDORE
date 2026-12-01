from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from dumbledore.safety.redaction import redact_secrets

SUMMARY_CHARS = 200

_SCHEMA = """
CREATE TABLE IF NOT EXISTS actions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    tool TEXT NOT NULL,
    args_json TEXT NOT NULL,
    risk TEXT NOT NULL,
    decision TEXT NOT NULL,
    approved INTEGER NOT NULL,
    ok INTEGER NOT NULL,
    error TEXT,
    summary TEXT NOT NULL,
    undo_json TEXT,
    undone_at REAL
);

-- The log is append-only. The one allowed change is stamping undone_at
-- once, on a row that has not been undone yet.
CREATE TRIGGER IF NOT EXISTS actions_no_delete
BEFORE DELETE ON actions
BEGIN
    SELECT RAISE(ABORT, 'action log is append-only');
END;

CREATE TRIGGER IF NOT EXISTS actions_only_undo
BEFORE UPDATE ON actions
WHEN OLD.undone_at IS NOT NULL
  OR NEW.id IS NOT OLD.id OR NEW.ts IS NOT OLD.ts OR NEW.tool IS NOT OLD.tool
  OR NEW.args_json IS NOT OLD.args_json OR NEW.risk IS NOT OLD.risk
  OR NEW.decision IS NOT OLD.decision OR NEW.approved IS NOT OLD.approved
  OR NEW.ok IS NOT OLD.ok OR NEW.error IS NOT OLD.error
  OR NEW.summary IS NOT OLD.summary OR NEW.undo_json IS NOT OLD.undo_json
BEGIN
    SELECT RAISE(ABORT, 'action log is append-only');
END;
"""


class ActionRecord(BaseModel):
    id: int
    ts: float
    tool: str
    args_json: str
    risk: str
    decision: str
    approved: bool
    ok: bool
    error: str | None
    summary: str
    undo_json: str | None
    undone_at: float | None


def short_summary(text: str) -> str:
    # Redact first, so a secret cut in half by the limit can't slip through.
    return redact_secrets(text)[:SUMMARY_CHARS]


def _safe_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_secrets(value)[:SUMMARY_CHARS]
    if isinstance(value, dict):
        return {str(k): _safe_value(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_safe_value(v) for v in value]
    return value


def safe_args_json(args: dict[str, Any]) -> str:
    return json.dumps(_safe_value(args), sort_keys=True, default=str)


_SINCE_RE = re.compile(r"^(\d+)([smhdw])$")
_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}


def parse_since(value: str, *, now: float | None = None) -> float:
    match = _SINCE_RE.match(value.strip())
    if not match:
        raise ValueError(f"Bad duration {value!r}; use something like 30m, 2h or 1d")
    seconds = int(match.group(1)) * _UNIT_SECONDS[match.group(2)]
    return (time.time() if now is None else now) - seconds


class ActionLog:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.db_path = self.data_dir / "actions.db"
        self.backup_dir = self.data_dir / "backups"
        self._prepare()

    def _prepare(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.backup_dir.mkdir(exist_ok=True, mode=0o700)
        os.chmod(self.backup_dir, 0o700)
        # Create the file ourselves so it is never world-readable, even briefly.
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

    def record(
        self,
        *,
        tool: str,
        args: dict[str, Any],
        risk: str,
        decision: str,
        approved: bool,
        ok: bool,
        error: str | None = None,
        summary: str = "",
        undo: dict[str, Any] | None = None,
    ) -> int:
        undo_json = json.dumps(undo, sort_keys=True) if undo is not None else None
        with closing(self._connect()) as conn:
            cur = conn.execute(
                "INSERT INTO actions (ts, tool, args_json, risk, decision, approved,"
                " ok, error, summary, undo_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    time.time(),
                    tool,
                    safe_args_json(args),
                    risk,
                    decision,
                    int(approved),
                    int(ok),
                    short_summary(error) if error else None,
                    short_summary(summary),
                    undo_json,
                ),
            )
            conn.commit()
            return int(cur.lastrowid or 0)

    @staticmethod
    def _to_record(row: sqlite3.Row) -> ActionRecord:
        data = dict(row)
        data["approved"] = bool(data["approved"])
        data["ok"] = bool(data["ok"])
        return ActionRecord(**data)

    def get(self, action_id: int) -> ActionRecord | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM actions WHERE id = ?", (action_id,)
            ).fetchone()
        return self._to_record(row) if row else None

    def list(
        self,
        *,
        tool: str | None = None,
        since_ts: float | None = None,
        limit: int = 20,
    ) -> list[ActionRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if tool:
            clauses.append("tool = ?")
            params.append(tool)
        if since_ts is not None:
            clauses.append("ts >= ?")
            params.append(since_ts)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, limit))
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT * FROM actions {where} ORDER BY id DESC LIMIT ?", params
            ).fetchall()
        return [self._to_record(r) for r in rows]

    def mark_undone(self, action_id: int) -> bool:
        with closing(self._connect()) as conn:
            cur = conn.execute(
                "UPDATE actions SET undone_at = ? WHERE id = ? AND undone_at IS NULL",
                (time.time(), action_id),
            )
            conn.commit()
            return cur.rowcount == 1
