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

from dumbledore.automation.schedule import Schedule
from dumbledore.safety.display import clean
from dumbledore.safety.redaction import redact_secrets

KINDS = ("brief", "watch_log", "watch_git", "ask")
NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
MAX_RULES = 50
MAX_INBOX = 200
MAX_TITLE = 120
MAX_BODY = 4000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL,
    schedule TEXT NOT NULL,
    params TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    last_run REAL,
    last_status TEXT,
    cursor TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS inbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    rule TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    is_read INTEGER NOT NULL DEFAULT 0
);
"""


class AutomationError(Exception):
    pass


class Rule(BaseModel):
    id: int
    name: str
    kind: str
    schedule: str
    params: dict[str, Any]
    enabled: bool
    created_at: float
    last_run: float | None
    last_status: str | None
    cursor: dict[str, Any]


class InboxItem(BaseModel):
    id: int
    ts: float
    rule: str
    title: str
    body: str
    is_read: bool


def safe_text(text: str, limit: int) -> str:
    """Anything stored or shown from an automation: no secrets, no terminal tricks."""
    return clean(redact_secrets(text))[:limit]


class AutomationStore:
    def __init__(self, data_dir: Path) -> None:
        folder = Path(data_dir)
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.db_path = folder / "automation.db"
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

    # --- rules ---------------------------------------------------------------

    @staticmethod
    def _rule(row: sqlite3.Row) -> Rule:
        data = dict(row)
        data["params"] = json.loads(data["params"])
        data["cursor"] = json.loads(data["cursor"])
        data["enabled"] = bool(data["enabled"])
        return Rule(**data)

    def add_rule(
        self, name: str, kind: str, schedule: str, params: dict[str, Any]
    ) -> Rule:
        if not NAME_RE.match(name):
            raise AutomationError(
                "A name uses lowercase letters, digits, - and _, and starts with a letter"
            )
        if kind not in KINDS:
            raise AutomationError(f"kind must be one of: {', '.join(KINDS)}")
        normalized = Schedule.parse(schedule).text  # raises ScheduleError on nonsense
        with closing(self._connect()) as conn:
            if conn.execute("SELECT COUNT(*) FROM rules").fetchone()[0] >= MAX_RULES:
                raise AutomationError(f"At most {MAX_RULES} automations")
            try:
                conn.execute(
                    "INSERT INTO rules (name, kind, schedule, params, created_at) VALUES (?,?,?,?,?)",
                    (
                        name,
                        kind,
                        normalized,
                        json.dumps(params, sort_keys=True),
                        time.time(),
                    ),
                )
                conn.commit()
            except sqlite3.IntegrityError:
                raise AutomationError(
                    f"There is already an automation called {name!r}"
                ) from None
        return self.get_rule(name)  # type: ignore[return-value]

    def get_rule(self, name: str) -> Rule | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM rules WHERE name = ?", (name,)).fetchone()
        return self._rule(row) if row else None

    def rules(self) -> list[Rule]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM rules ORDER BY id").fetchall()
        return [self._rule(r) for r in rows]

    def remove_rule(self, name: str) -> bool:
        with closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM rules WHERE name = ?", (name,))
            conn.commit()
            return cur.rowcount == 1

    def set_enabled(self, name: str, enabled: bool) -> bool:
        with closing(self._connect()) as conn:
            cur = conn.execute(
                "UPDATE rules SET enabled = ? WHERE name = ?", (int(enabled), name)
            )
            conn.commit()
            return cur.rowcount == 1

    def record_run(
        self,
        name: str,
        status: str,
        cursor: dict[str, Any] | None = None,
        *,
        now: float | None = None,
    ) -> None:
        with closing(self._connect()) as conn:
            if cursor is None:
                conn.execute(
                    "UPDATE rules SET last_run = ?, last_status = ? WHERE name = ?",
                    (time.time() if now is None else now, safe_text(status, 200), name),
                )
            else:
                conn.execute(
                    "UPDATE rules SET last_run = ?, last_status = ?, cursor = ? WHERE name = ?",
                    (
                        time.time() if now is None else now,
                        safe_text(status, 200),
                        json.dumps(cursor),
                        name,
                    ),
                )
            conn.commit()

    # --- inbox -----------------------------------------------------------------

    def post(self, rule: str, title: str, body: str) -> int:
        with closing(self._connect()) as conn:
            cur = conn.execute(
                "INSERT INTO inbox (ts, rule, title, body) VALUES (?,?,?,?)",
                (
                    time.time(),
                    rule,
                    safe_text(title, MAX_TITLE),
                    safe_text(body, MAX_BODY),
                ),
            )
            conn.execute(
                "DELETE FROM inbox WHERE id NOT IN (SELECT id FROM inbox ORDER BY id DESC LIMIT ?)",
                (MAX_INBOX,),
            )
            conn.commit()
            return int(cur.lastrowid or 0)

    def inbox(self, *, unread_only: bool = False, limit: int = 50) -> list[InboxItem]:
        where = "WHERE is_read = 0" if unread_only else ""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT * FROM inbox {where} ORDER BY id DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        return [InboxItem(**{**dict(r), "is_read": bool(r["is_read"])}) for r in rows]

    def read(self, item_id: int) -> InboxItem | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM inbox WHERE id = ?", (item_id,)
            ).fetchone()
            if row is None:
                return None
            conn.execute("UPDATE inbox SET is_read = 1 WHERE id = ?", (item_id,))
            conn.commit()
        return InboxItem(**{**dict(row), "is_read": True})

    def clear_inbox(self) -> int:
        with closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM inbox")
            conn.commit()
            return cur.rowcount
