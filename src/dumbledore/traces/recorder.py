from __future__ import annotations

import getpass
import hashlib
import json
import os
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from dumbledore.agent.loop import AgentResult
from dumbledore.llm_types import ChatMessage
from dumbledore.safety.redaction import redact_secrets

MAX_TURN_CHARS = 3_000
MAX_QUESTION_CHARS = 2_000
MAX_TRACES = 5_000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS prompts (
    hash TEXT PRIMARY KEY,
    text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    prompt_hash TEXT NOT NULL,
    turns TEXT NOT NULL,
    outcome TEXT NOT NULL,
    steps INTEGER NOT NULL,
    denied INTEGER NOT NULL,
    tool_errors INTEGER NOT NULL,
    rating TEXT
);
"""


def scrub_prompt(text: str) -> str:
    """The system prompt also describes this machine: keep the shape, drop the specifics."""
    text = scrub(text, 60_000)
    text = re.sub(r"(?m)^CWD: .*$", "CWD: ~/project", text)
    return re.sub(r"(?m)^Git: .*$", "Git: main (dirty: no)", text)


class Trace(BaseModel):
    id: int
    ts: float
    prompt: str
    turns: list[dict[str, str]]
    outcome: str
    steps: int
    denied: int
    tool_errors: int
    rating: str | None


def anonymize(text: str) -> str:
    """Remove what ties a recording to this person or machine."""
    home = str(Path.home())
    text = text.replace(home, "~")
    try:
        user = getpass.getuser()
    except Exception:  # noqa: BLE001 - getuser can fail in odd environments
        user = ""
    if len(user) >= 3:
        text = re.sub(rf"\b{re.escape(user)}\b", "user", text)
    return text


def scrub(text: str, limit: int) -> str:
    return anonymize(redact_secrets(text))[:limit]


class TraceRecorder:
    """Keeps finished agent runs on this computer so they can become training data.

    Off unless the user turns it on. Secrets, the home folder and the user name are
    removed before anything is stored, and nothing leaves the machine.
    """

    def __init__(self, data_dir: Path) -> None:
        folder = Path(data_dir) / "traces"
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(folder, 0o700)
        self.db_path = folder / "traces.db"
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

    def __call__(
        self, question: str, transcript: list[ChatMessage], result: AgentResult
    ) -> None:
        self.record(question, transcript, result)

    def record(
        self, question: str, transcript: list[ChatMessage], result: AgentResult
    ) -> int | None:
        if not transcript or transcript[0].role != "system":
            return None
        prompt = scrub_prompt(transcript[0].content)
        digest = hashlib.sha256(prompt.encode()).hexdigest()[:16]
        turns = [
            {"role": m.role, "content": scrub(m.content, MAX_TURN_CHARS)}
            for m in transcript[1:]
        ]
        if turns:
            turns[0]["content"] = scrub(question, MAX_QUESTION_CHARS)
        outcome = "partial" if result.partial else "ok" if result.ok else "error"
        denied = sum(1 for e in result.events if not e.approved)
        errors = sum(
            1 for e in result.events if e.result is not None and not e.result.ok
        )
        with closing(self._connect()) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO prompts (hash, text) VALUES (?, ?)",
                (digest, prompt),
            )
            cur = conn.execute(
                "INSERT INTO traces (ts, prompt_hash, turns, outcome, steps, denied, tool_errors) VALUES (?,?,?,?,?,?,?)",
                (
                    time.time(),
                    digest,
                    json.dumps(turns),
                    outcome,
                    result.steps,
                    denied,
                    errors,
                ),
            )
            conn.execute(
                "DELETE FROM traces WHERE id NOT IN (SELECT id FROM traces ORDER BY id DESC LIMIT ?)",
                (MAX_TRACES,),
            )
            conn.execute(
                "DELETE FROM prompts WHERE hash NOT IN (SELECT prompt_hash FROM traces)"
            )
            conn.commit()
            return int(cur.lastrowid or 0)

    @staticmethod
    def _trace(row: sqlite3.Row, prompt: str) -> Trace:
        data: dict[str, Any] = dict(row)
        data.pop("prompt_hash")
        data["turns"] = json.loads(data["turns"])
        return Trace(prompt=prompt, **data)

    def list(self, *, limit: int = 50) -> list[Trace]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT t.*, p.text AS prompt_text FROM traces t JOIN prompts p ON p.hash = t.prompt_hash "
                "ORDER BY t.id DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        return [self._trace(r, r["prompt_text"]) for r in rows]

    def all(self) -> list[Trace]:
        return self.list(limit=MAX_TRACES)

    def rate(self, trace_id: int, rating: str) -> bool:
        if rating not in {"good", "bad"}:
            raise ValueError("rating must be good or bad")
        with closing(self._connect()) as conn:
            cur = conn.execute(
                "UPDATE traces SET rating = ? WHERE id = ?", (rating, trace_id)
            )
            conn.commit()
            return cur.rowcount == 1

    def count(self) -> int:
        with closing(self._connect()) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM traces").fetchone()[0])

    def clear(self) -> int:
        with closing(self._connect()) as conn:
            n = conn.execute("DELETE FROM traces").rowcount
            conn.execute("DELETE FROM prompts")
            conn.commit()
            return n
