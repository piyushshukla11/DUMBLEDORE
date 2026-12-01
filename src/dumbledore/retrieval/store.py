from __future__ import annotations

import os
import sqlite3
from array import array
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from dumbledore.retrieval.chunker import Chunk


class IndexStatus(BaseModel):
    roots: list[str]
    file_count: int
    chunk_count: int
    embedded_count: int


def pack_embedding(vec: list[float]) -> bytes:
    return array("f", vec).tobytes()


def unpack_embedding(blob: bytes) -> array[float]:
    arr = array("f")
    arr.frombytes(blob)
    return arr


class IndexStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not db_path.exists():
            fd = os.open(db_path, os.O_CREAT | os.O_RDWR, 0o600)
            os.close(fd)
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS roots (
                path TEXT PRIMARY KEY,
                added_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS files (
                path TEXT PRIMARY KEY,
                root TEXT NOT NULL,
                mtime REAL NOT NULL,
                size INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                extension TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                text TEXT NOT NULL,
                embedding BLOB
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                text,
                content='chunks',
                content_rowid='id'
            );
            """
        )
        self._conn.commit()

    def add_root(self, root: Path) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO roots (path, added_at) VALUES (?, ?)",
            (str(root.resolve()), datetime.now(UTC).isoformat()),
        )
        self._conn.commit()

    def list_roots(self) -> list[str]:
        rows = self._conn.execute("SELECT path FROM roots ORDER BY path").fetchall()
        return [str(r["path"]) for r in rows]

    def remove_root(self, root: Path) -> int:
        root_str = str(root.resolve())
        file_rows = self._conn.execute(
            "SELECT path FROM files WHERE root = ?",
            (root_str,),
        ).fetchall()
        for row in file_rows:
            self.delete_file(str(row["path"]))
        cur = self._conn.execute("DELETE FROM roots WHERE path = ?", (root_str,))
        self._conn.commit()
        return cur.rowcount

    def get_file(self, path: str) -> dict[str, object] | None:
        row = self._conn.execute(
            "SELECT path, root, mtime, size, sha256, extension FROM files WHERE path = ?",
            (path,),
        ).fetchone()
        return dict(row) if row is not None else None

    def list_files_under(self, root: str) -> list[str]:
        rows = self._conn.execute(
            "SELECT path FROM files WHERE root = ?",
            (root,),
        ).fetchall()
        return [str(r["path"]) for r in rows]

    def delete_file(self, path: str) -> None:
        chunk_rows = self._conn.execute(
            "SELECT id, text FROM chunks WHERE path = ?",
            (path,),
        ).fetchall()
        for row in chunk_rows:
            self._conn.execute(
                "INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES('delete', ?, ?)",
                (row["id"], row["text"]),
            )
        self._conn.execute("DELETE FROM chunks WHERE path = ?", (path,))
        self._conn.execute("DELETE FROM files WHERE path = ?", (path,))
        self._conn.commit()

    def upsert_file_chunks(
        self,
        *,
        path: str,
        root: str,
        mtime: float,
        size: int,
        sha256: str,
        extension: str,
        chunks: list[Chunk],
        embeddings: list[list[float] | None] | None = None,
    ) -> None:
        self.delete_file(path)
        self._conn.execute(
            "INSERT INTO files (path, root, mtime, size, sha256, extension) VALUES (?, ?, ?, ?, ?, ?)",
            (path, root, mtime, size, sha256, extension),
        )
        for idx, chunk in enumerate(chunks):
            emb = embeddings[idx] if embeddings and idx < len(embeddings) else None
            blob = pack_embedding(emb) if emb is not None else None
            cur = self._conn.execute(
                "INSERT INTO chunks (path, start_line, end_line, text, embedding) VALUES (?, ?, ?, ?, ?)",
                (chunk.path, chunk.start_line, chunk.end_line, chunk.text, blob),
            )
            self._conn.execute(
                "INSERT INTO chunks_fts(rowid, text) VALUES (?, ?)",
                (cur.lastrowid, chunk.text),
            )
        self._conn.commit()

    def search_bm25(
        self,
        fts_query: str,
        *,
        limit: int = 20,
        min_mtime: float | None = None,
        extension: str | None = None,
    ) -> list[tuple[int, str, int, int, str, float]]:
        if not fts_query.strip():
            return []
        sql = (
            "SELECT c.id, c.path, c.start_line, c.end_line, c.text, bm25(chunks_fts) AS rank "
            "FROM chunks_fts "
            "JOIN chunks c ON chunks_fts.rowid = c.id "
            "JOIN files f ON c.path = f.path "
            "WHERE chunks_fts MATCH ?"
        )
        params: list[object] = [fts_query]
        if min_mtime is not None:
            sql += " AND f.mtime >= ?"
            params.append(min_mtime)
        if extension is not None:
            sql += " AND f.extension = ?"
            params.append(extension)
        sql += " ORDER BY rank LIMIT ?"
        params.append(limit)
        rows = self._conn.execute(sql, params).fetchall()
        return [
            (
                int(r["id"]),
                str(r["path"]),
                int(r["start_line"]),
                int(r["end_line"]),
                str(r["text"]),
                float(r["rank"]),
            )
            for r in rows
        ]

    def iter_embeddings(
        self,
        *,
        min_mtime: float | None = None,
        extension: str | None = None,
    ) -> list[tuple[int, str, int, int, str, bytes]]:
        sql = (
            "SELECT c.id, c.path, c.start_line, c.end_line, c.text, c.embedding "
            "FROM chunks c JOIN files f ON c.path = f.path "
            "WHERE c.embedding IS NOT NULL"
        )
        params: list[object] = []
        if min_mtime is not None:
            sql += " AND f.mtime >= ?"
            params.append(min_mtime)
        if extension is not None:
            sql += " AND f.extension = ?"
            params.append(extension)
        rows = self._conn.execute(sql, params).fetchall()
        return [
            (
                int(r["id"]),
                str(r["path"]),
                int(r["start_line"]),
                int(r["end_line"]),
                str(r["text"]),
                bytes(r["embedding"]),
            )
            for r in rows
        ]

    def status(self) -> IndexStatus:
        roots = self.list_roots()
        file_count = int(self._conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])
        chunk_count = int(
            self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        )
        embedded_count = int(
            self._conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL"
            ).fetchone()[0]
        )
        return IndexStatus(
            roots=roots,
            file_count=file_count,
            chunk_count=chunk_count,
            embedded_count=embedded_count,
        )
