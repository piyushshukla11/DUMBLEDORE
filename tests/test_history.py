from __future__ import annotations

import stat
from pathlib import Path

from dumbledore.env.history import (
    MAX_HISTORY_ENTRIES,
    MAX_OUTPUT_LINES,
    append_history,
    history_file_path,
    latest_failure,
    load_history,
    redact_secrets,
)


def test_ring_buffer_limit_and_permissions(tmp_path: Path) -> None:
    for i in range(MAX_HISTORY_ENTRIES + 10):
        append_history(
            tmp_path,
            command=f"echo {i}",
            exit_code=0 if i % 2 == 0 else 1,
            cwd=str(tmp_path),
        )

    entries = load_history(tmp_path)
    assert len(entries) == MAX_HISTORY_ENTRIES
    assert entries[0].command == "echo 10"
    assert entries[-1].command == f"echo {MAX_HISTORY_ENTRIES + 9}"

    mode = stat.S_IMODE(history_file_path(tmp_path).stat().st_mode)
    assert mode == 0o600


def test_output_truncation_to_200_lines(tmp_path: Path) -> None:
    big_output = "\n".join(f"line {i}" for i in range(300))
    entry = append_history(
        tmp_path,
        command="make test",
        exit_code=2,
        cwd=str(tmp_path),
        output=big_output,
    )
    lines = entry.output.splitlines()
    assert len(lines) == MAX_OUTPUT_LINES
    assert lines[0] == "line 100"
    assert lines[-1] == "line 299"


def test_redact_secrets() -> None:
    raw = (
        "starting\n"
        "password=supersecret\n"
        "API_KEY: abc123\n"
        "Authorization: Bearer xyz\n"
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIEowIBAAKCAQEA\n"
        "-----END RSA PRIVATE KEY-----\n"
        "done\n"
    )
    cleaned = redact_secrets(raw)
    assert "supersecret" not in cleaned
    assert "abc123" not in cleaned
    assert "Bearer xyz" not in cleaned
    assert "MIIEowIBAAKCAQEA" not in cleaned
    assert "[REDACTED]" in cleaned
    assert "[REDACTED PRIVATE KEY]" in cleaned
    assert "starting" in cleaned
    assert "done" in cleaned


def test_latest_failure_offset(tmp_path: Path) -> None:
    assert latest_failure(tmp_path) is None
    append_history(tmp_path, command="cmd1", exit_code=1, cwd=str(tmp_path))
    append_history(tmp_path, command="cmd2", exit_code=0, cwd=str(tmp_path))
    append_history(tmp_path, command="cmd3", exit_code=2, cwd=str(tmp_path))

    assert latest_failure(tmp_path, offset=1).command == "cmd3"
    assert latest_failure(tmp_path, offset=2).command == "cmd1"
    assert latest_failure(tmp_path, offset=3) is None
