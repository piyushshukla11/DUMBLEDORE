from __future__ import annotations

import os
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from pydantic import BaseModel

from dumbledore.retrieval.search import sanitize_fts_query
from dumbledore.safety.display import clean
from dumbledore.safety.redaction import redact_secrets

MAX_TEXT = 300
MAX_MEMORIES = 1000
KINDS = ("fact", "preference", "project", "decision")
CONTEXT_LIMIT = 5
CONTEXT_CHARS = 1200

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    norm TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL,
    source TEXT NOT NULL,
    created_at REAL NOT NULL,
    last_used REAL,
    uses INTEGER NOT NULL DEFAULT 0,
    pinned INTEGER NOT NULL DEFAULT 0
);
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(text, content='memories', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
"""


class MemoryStoreError(Exception):
    """Something cannot be remembered (kept apart from the built-in MemoryError)."""


class Memory(BaseModel):
    id: int
    text: str
    kind: str
    source: str
    created_at: float
    last_used: float | None
    uses: int
    pinned: bool


def _normalize(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def check_text(text: str) -> str:
    """Return the text as it would be stored, or raise if it must not be stored."""
    single = " ".join(text.split())
    if not single:
        raise MemoryStoreError("There is nothing to remember")
    if len(single) > MAX_TEXT:
        raise MemoryStoreError(
            f"Keep it under {MAX_TEXT} characters: one short fact at a time"
        )
    if redact_secrets(single) != single:
        raise MemoryStoreError(
            "That looks like it contains a secret, so I will not store it"
        )
    if clean(single) != single:
        raise MemoryStoreError("That contains control or hidden characters")
    return single


class MemoryStore:
    def __init__(self, data_dir: Path) -> None:
        folder = Path(data_dir)
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.db_path = folder / "memory.db"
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
        self,
        text: str,
        *,
        kind: str = "fact",
        source: str = "manual",
        pinned: bool = False,
    ) -> tuple[int, bool]:
        """Remember something. Returns (id, created); a repeat returns the existing one."""
        if kind not in KINDS:
            raise MemoryStoreError(f"kind must be one of: {', '.join(KINDS)}")
        stored = check_text(text)
        norm = _normalize(stored)
        if not norm:
            raise MemoryStoreError("There is nothing to remember")
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT id FROM memories WHERE norm = ?", (norm,)
            ).fetchone()
            if row:
                return int(row["id"]), False
            count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            if count >= MAX_MEMORIES:
                raise MemoryStoreError(
                    f"Memory is full ({MAX_MEMORIES}). Forget something first"
                )
            cur = conn.execute(
                "INSERT INTO memories (text, norm, kind, source, created_at, pinned) VALUES (?,?,?,?,?,?)",
                (stored, norm, kind, source, time.time(), int(pinned)),
            )
            conn.commit()
            return int(cur.lastrowid or 0), True

    @staticmethod
    def _row(row: sqlite3.Row) -> Memory:
        data = dict(row)
        data.pop("norm", None)
        data["pinned"] = bool(data["pinned"])
        return Memory(**data)

    def list(self, *, kind: str | None = None, limit: int = 200) -> list[Memory]:
        where, params = ("WHERE kind = ?", [kind]) if kind else ("", [])
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT * FROM memories {where} ORDER BY pinned DESC, id DESC LIMIT ?",
                [*params, max(1, limit)],
            ).fetchall()
        return [self._row(r) for r in rows]

    def search(self, query: str, *, limit: int = CONTEXT_LIMIT) -> list[Memory]:
        fts = sanitize_fts_query(query)
        if not fts:
            return []
        with closing(self._connect()) as conn:
            try:
                rows = conn.execute(
                    "SELECT m.* FROM memories_fts JOIN memories m ON memories_fts.rowid = m.id "
                    "WHERE memories_fts MATCH ? ORDER BY bm25(memories_fts) LIMIT ?",
                    (fts, max(1, limit)),
                ).fetchall()
            except sqlite3.OperationalError:
                return []
        return [self._row(r) for r in rows]

    def pinned(self, limit: int = CONTEXT_LIMIT) -> list[Memory]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM memories WHERE pinned = 1 ORDER BY id LIMIT ?", (limit,)
            ).fetchall()
        return [self._row(r) for r in rows]

    def touch(self, ids: list[int]) -> None:
        if not ids:
            return
        with closing(self._connect()) as conn:
            conn.executemany(
                "UPDATE memories SET uses = uses + 1, last_used = ? WHERE id = ?",
                [(time.time(), i) for i in ids],
            )
            conn.commit()

    def forget(self, memory_id: int) -> bool:
        with closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            conn.commit()
            return cur.rowcount == 1

    def clear(self) -> int:
        with closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM memories")
            conn.commit()
            return cur.rowcount

    def context_for(self, question: str) -> str:
        """The few saved notes most relevant to a question, ready for the prompt."""
        found: dict[int, Memory] = {m.id: m for m in self.pinned()}
        for memory in self.search(question):
            found.setdefault(memory.id, memory)
        chosen: list[Memory] = []
        total = 0
        for memory in found.values():
            if total + len(memory.text) > CONTEXT_CHARS or len(chosen) >= CONTEXT_LIMIT:
                break
            chosen.append(memory)
            total += len(memory.text)
        self.touch([m.id for m in chosen])
        return "\n".join(f"- ({m.kind}) {m.text}" for m in chosen)
