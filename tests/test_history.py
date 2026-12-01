from __future__ import annotations

import stat
import subprocess
import sys
from pathlib import Path

from dumbledore.env.history import (
    COMPACT_THRESHOLD,
    MAX_HISTORY_ENTRIES,
    MAX_OUTPUT_LINES,
    HistoryEntry,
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


def test_redact_secrets_all_patterns_in_command_and_output(tmp_path: Path) -> None:
    samples = [
        ("curl -H 'Authorization: Bearer tok_12345' https://x", "tok_12345"),
        ("export GH=ghp_1234567890abcdefghij123456", "ghp_1234567890abcdefghij123456"),
        ("export PAT=github_pat_abcdef123456", "github_pat_abcdef123456"),
        ("AWS=AKIA1234567890ABCDEF", "AKIA1234567890ABCDEF"),
        ("OPENAI=sk-proj1234567890abcdefghij", "sk-proj1234567890abcdefghij"),
        ("SLACK=xoxb-12345-67890-abcdef", "xoxb-12345-67890-abcdef"),
        ("git clone https://user:s3cr3t@github.com/a/b", "s3cr3t"),
        ("mysql -u root -pMySecretPass db", "MySecretPass"),
        ("cli --password mypass --token mytok", "mypass"),
        ("export AWS_SECRET_ACCESS_KEY=fake-secret-999", "fake-secret-999"),
        ("curl --user bob:fake-pw-123 https://example.com", "fake-pw-123"),
        ("curl -u bob:fake-pw-456 https://example.com", "fake-pw-456"),
    ]
    for raw, secret in samples:
        redacted = redact_secrets(raw)
        assert secret not in redacted
        assert "[REDACTED]" in redacted

    quoted_bearer = redact_secrets("curl -H 'Authorization: Bearer fake-tok' https://x")
    assert quoted_bearer == "curl -H 'Authorization: Bearer [REDACTED]' https://x"

    key_block = (
        "before\n"
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIEowIBAAKCAQEA\n"
        "-----END RSA PRIVATE KEY-----\n"
        "after"
    )
    cleaned = redact_secrets(key_block)
    assert "MIIEowIBAAKCAQEA" not in cleaned
    assert "[REDACTED PRIVATE KEY]" in cleaned
    assert "before" in cleaned
    assert "after" in cleaned

    entry = append_history(
        tmp_path,
        command="mysql -u root -pMySecretPass db",
        exit_code=1,
        cwd=str(tmp_path),
        output="Authorization: Bearer tok_12345",
    )
    assert "MySecretPass" not in entry.command
    assert "tok_12345" not in entry.output


def test_load_history_orders_by_timestamp(tmp_path: Path) -> None:
    append_history(
        tmp_path,
        command="second",
        exit_code=0,
        cwd=".",
        timestamp="2026-01-01T00:00:02+00:00",
    )
    append_history(
        tmp_path,
        command="first",
        exit_code=0,
        cwd=".",
        timestamp="2026-01-01T00:00:01+00:00",
    )
    entries = load_history(tmp_path)
    assert [e.command for e in entries] == ["first", "second"]


def test_concurrent_appends_stay_valid_jsonl(tmp_path: Path) -> None:
    worker = (
        "from pathlib import Path; "
        "from dumbledore.env.history import append_history; "
        f"d = Path({str(tmp_path)!r}); "
        "[append_history(d, command=f'cmd_{i}', exit_code=0, cwd='.') for i in range(50)]"
    )
    procs = [
        subprocess.Popen([sys.executable, "-c", worker])
        for _ in range(4)
    ]
    for proc in procs:
        assert proc.wait(timeout=15) == 0

    lines = history_file_path(tmp_path).read_text(encoding="utf-8").splitlines()
    assert 1 <= len(lines) <= COMPACT_THRESHOLD
    for line in lines:
        HistoryEntry.model_validate_json(line)
    assert len(load_history(tmp_path)) == MAX_HISTORY_ENTRIES


def test_latest_failure_offset(tmp_path: Path) -> None:
    assert latest_failure(tmp_path) is None
    append_history(tmp_path, command="cmd1", exit_code=1, cwd=str(tmp_path))
    append_history(tmp_path, command="cmd2", exit_code=0, cwd=str(tmp_path))
    append_history(tmp_path, command="cmd3", exit_code=2, cwd=str(tmp_path))

    assert latest_failure(tmp_path, offset=1).command == "cmd3"
    assert latest_failure(tmp_path, offset=2).command == "cmd1"
    assert latest_failure(tmp_path, offset=3) is None
