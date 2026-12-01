from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

from pydantic import BaseModel

from dumbledore.retrieval.chunker import chunk_text
from dumbledore.retrieval.store import IndexStore
from dumbledore.safety.redaction import has_private_key_block, redact_secrets
from dumbledore.tools.paths import PathAccessError, is_sensitive_path, validate_path

MAX_INDEX_FILE_BYTES = 1_048_576
_IGNORED_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    "target",
}
_IGNORED_EXTS = {".pyc", ".pyo", ".so", ".dll", ".exe", ".bin"}

Embedder = Callable[[list[str]], Awaitable[list[list[float]] | None]]


class IndexStats(BaseModel):
    indexed: int = 0
    skipped: int = 0
    removed: int = 0


def _git_files(root: Path) -> list[Path] | None:
    if shutil.which("git") is None:
        return None
    try:
        proc = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=root,
            capture_output=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    paths: list[Path] = []
    for raw in proc.stdout.split(b"\x00"):
        if raw:
            paths.append(root / raw.decode("utf-8", errors="replace"))
    return paths


def _walk_files(root: Path) -> list[Path]:
    git_list = _git_files(root)
    if git_list is not None:
        return [p for p in git_list if p.is_file()]

    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _IGNORED_DIRS]
        for name in filenames:
            candidate = Path(dirpath) / name
            if candidate.suffix.lower() not in _IGNORED_EXTS:
                found.append(candidate)
    return found


def _read_valid_text(path: Path) -> str | None:
    try:
        size = path.stat().st_size
    except OSError:
        return None
    if size > MAX_INDEX_FILE_BYTES:
        return None
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in raw:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


async def index_directory(
    store: IndexStore,
    root: Path,
    *,
    allowed_roots: Sequence[Path],
    embedder: Embedder | None = None,
) -> IndexStats:
    resolved_root = validate_path(root, allowed_roots)
    if not resolved_root.is_dir():
        raise PathAccessError(f"Not a directory: {resolved_root}")

    store.add_root(resolved_root)
    root_str = str(resolved_root)
    stats = IndexStats()
    seen_paths: set[str] = set()

    for file_path in _walk_files(resolved_root):
        if is_sensitive_path(file_path):
            stats.skipped += 1
            continue
        try:
            resolved_file = file_path.resolve()
        except OSError:
            stats.skipped += 1
            continue
        if not resolved_file.is_relative_to(resolved_root):
            stats.skipped += 1
            continue

        file_str = str(resolved_file)
        seen_paths.add(file_str)

        try:
            st = resolved_file.stat()
        except OSError:
            stats.skipped += 1
            continue

        existing = store.get_file(file_str)
        if (
            existing is not None
            and existing["mtime"] == st.st_mtime
            and existing["size"] == st.st_size
        ):
            stats.skipped += 1
            continue

        text = _read_valid_text(resolved_file)
        if text is None or has_private_key_block(text):
            stats.skipped += 1
            continue

        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if existing is not None and existing["sha256"] == digest:
            stats.skipped += 1
            continue

        chunks = [
            chunk.model_copy(update={"text": redact_secrets(chunk.text)})
            for chunk in chunk_text(file_str, text)
        ]
        embeddings: list[list[float] | None] | None = None
        if embedder is not None and chunks:
            vecs = await embedder([c.text for c in chunks])
            if vecs is not None and len(vecs) == len(chunks):
                embeddings = list(vecs)

        store.upsert_file_chunks(
            path=file_str,
            root=root_str,
            mtime=st.st_mtime,
            size=st.st_size,
            sha256=digest,
            extension=resolved_file.suffix.lower(),
            chunks=chunks,
            embeddings=embeddings,
        )
        stats.indexed += 1

    for old_path in store.list_files_under(root_str):
        if old_path not in seen_paths:
            store.delete_file(old_path)
            stats.removed += 1

    return stats
