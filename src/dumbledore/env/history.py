from __future__ import annotations

import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ValidationError

MAX_HISTORY_ENTRIES = 50
MAX_OUTPUT_LINES = 200

_SECRET_LINE_RE = re.compile(
    r"(?i)(password|passwd|token|secret|api[_-]?key|authorization)\s*[=:]"
)
_PRIVATE_KEY_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)


class HistoryEntry(BaseModel):
    command: str
    exit_code: int
    cwd: str
    timestamp: str
    output: str = ""


def redact_secrets(text: str) -> str:
    if not text:
        return ""
    cleaned = _PRIVATE_KEY_BLOCK_RE.sub("[REDACTED PRIVATE KEY]", text)
    lines: list[str] = []
    for line in cleaned.splitlines():
        if _SECRET_LINE_RE.search(line):
            lines.append("[REDACTED]")
        else:
            lines.append(line)
    return "\n".join(lines)


def _truncate_lines(text: str, max_lines: int = MAX_OUTPUT_LINES) -> str:
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text
    return "\n".join(lines[-max_lines:])


def history_file_path(data_dir: Path) -> Path:
    return data_dir / "history.json"


def load_history(data_dir: Path) -> list[HistoryEntry]:
    path = history_file_path(data_dir)
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(raw, list):
        return []
    entries: list[HistoryEntry] = []
    for item in raw:
        try:
            entries.append(HistoryEntry.model_validate(item))
        except ValidationError:
            pass
    return entries


def append_history(
    data_dir: Path,
    *,
    command: str,
    exit_code: int,
    cwd: str,
    output: str = "",
    timestamp: str | None = None,
) -> HistoryEntry:
    data_dir.mkdir(parents=True, exist_ok=True)
    sanitized_output = _truncate_lines(redact_secrets(output))
    entry = HistoryEntry(
        command=command,
        exit_code=exit_code,
        cwd=cwd,
        timestamp=timestamp or datetime.now(UTC).isoformat(),
        output=sanitized_output,
    )

    entries = load_history(data_dir)
    entries.append(entry)
    entries = entries[-MAX_HISTORY_ENTRIES:]

    path = history_file_path(data_dir)
    payload = json.dumps([e.model_dump() for e in entries], indent=2)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, payload.encode("utf-8"))
    finally:
        os.close(fd)
    os.chmod(path, 0o600)
    return entry


def latest_failure(data_dir: Path, *, offset: int = 1) -> HistoryEntry | None:
    if offset < 1:
        return None
    failures = [e for e in load_history(data_dir) if e.exit_code != 0]
    if len(failures) < offset:
        return None
    return failures[-offset]
