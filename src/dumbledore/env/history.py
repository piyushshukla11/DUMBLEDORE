from __future__ import annotations

import fcntl
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ValidationError

from dumbledore.safety.redaction import redact_secrets

MAX_HISTORY_ENTRIES = 50
COMPACT_THRESHOLD = 100
MAX_OUTPUT_LINES = 200


class HistoryEntry(BaseModel):
    command: str
    exit_code: int
    cwd: str
    timestamp: str
    output: str = ""


def _truncate_lines(text: str, max_lines: int = MAX_OUTPUT_LINES) -> str:
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text
    return "\n".join(lines[-max_lines:])


def history_file_path(data_dir: Path) -> Path:
    return data_dir / "history.jsonl"


def load_history(data_dir: Path) -> list[HistoryEntry]:
    path = history_file_path(data_dir)
    if not path.is_file():
        return []
    try:
        raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []

    entries: list[HistoryEntry] = []
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            entries.append(HistoryEntry.model_validate_json(stripped))
        except ValidationError:
            continue
    entries.sort(key=lambda e: e.timestamp)
    return entries[-MAX_HISTORY_ENTRIES:]


def _compact_locked(path: Path, data_dir: Path) -> None:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return
    if len(lines) <= COMPACT_THRESHOLD:
        return

    kept = [ln for ln in lines if ln.strip()][-MAX_HISTORY_ENTRIES:]
    payload = ("\n".join(kept) + "\n") if kept else ""

    fd, tmp_name = tempfile.mkstemp(dir=data_dir, prefix=".history.", suffix=".tmp")
    try:
        os.write(fd, payload.encode("utf-8"))
    finally:
        os.close(fd)
    os.replace(tmp_name, path)


def append_history(
    data_dir: Path,
    *,
    command: str,
    exit_code: int,
    cwd: str,
    output: str = "",
    timestamp: str | None = None,
) -> HistoryEntry:
    data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    entry = HistoryEntry(
        command=redact_secrets(command),
        exit_code=exit_code,
        cwd=cwd,
        timestamp=timestamp or datetime.now(UTC).isoformat(),
        output=_truncate_lines(redact_secrets(output)),
    )

    path = history_file_path(data_dir)
    line_bytes = (entry.model_dump_json() + "\n").encode("utf-8")

    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            os.write(fd, line_bytes)
            _compact_locked(path, data_dir)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)

    return entry


def latest_failure(data_dir: Path, *, offset: int = 1) -> HistoryEntry | None:
    if offset < 1:
        return None
    failures = [e for e in load_history(data_dir) if e.exit_code != 0]
    if len(failures) < offset:
        return None
    return failures[-offset]
