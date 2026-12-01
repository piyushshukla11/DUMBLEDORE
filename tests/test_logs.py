from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from dumbledore.tools.logs import (
    AnalyzeLogArgs,
    AnalyzeLogTool,
    Drain,
    JournalError,
    analyze_lines,
    mask_line,
    read_journal,
    read_log_lines,
    render_analysis,
    validate_since,
    validate_unit,
)
from dumbledore.tools.paths import PathAccessError

LOG = [
    "2024-05-01 10:00:01 INFO user 101 logged in from 10.0.0.5",
    "2024-05-01 10:00:02 INFO user 202 logged in from 10.0.0.9",
    "2024-05-01 10:00:03 INFO user 303 logged in from 192.168.1.7",
    "2024-05-01 10:00:04 WARN disk usage at 91 percent on /var/lib/data",
    "2024-05-01 10:00:05 ERROR connection to db-1 refused (code 111)",
    "2024-05-01 10:00:06 ERROR connection to db-2 refused (code 111)",
    "2024-05-01 10:00:07 INFO request 7f3a9c2b1d handled in 12 ms",
    "2024-05-01 10:00:08 INFO request 91ab33ff02 handled in 40 ms",
]


def test_mask_line_hides_variables() -> None:
    masked = mask_line(
        "2024-05-01T10:00:00Z id 550e8400-e29b-41d4-a716-446655440000 "
        "ip 10.1.2.3:8080 ptr 0xdeadbeef path /var/log/app.log n 42"
    )
    for leaked in ("2024", "550e8400", "10.1.2.3", "deadbeef", "/var/log", "42"):
        assert leaked not in masked
    assert "id" in masked and "ip" in masked


def test_drain_groups_similar_lines() -> None:
    result = analyze_lines(LOG)
    templates = {c.text(): c.count for c in result.clusters}
    login = [t for t in templates if "logged in" in t]
    assert len(login) == 1 and templates[login[0]] == 3
    handled = [t for t in templates if "handled in" in t]
    assert len(handled) == 1 and templates[handled[0]] == 2


def test_drain_wildcards_differing_tokens() -> None:
    result = analyze_lines(LOG)
    refused = next(c for c in result.clusters if "refused" in c.text())
    assert refused.count == 2
    assert "<*>" in refused.text()
    assert "db-1" not in refused.text()


def test_drain_keeps_different_lines_apart() -> None:
    d = Drain()
    d.add("service started cleanly now", 0)
    d.add("totally unrelated message text here", 1)
    assert len(d.clusters) == 2


def test_error_warning_and_first_error() -> None:
    result = analyze_lines(LOG)
    assert result.with_level("warning")
    errors = result.with_level("error")
    assert len(errors) == 1 and errors[0].count == 2
    first = result.first_error()
    assert first is not None and first.first_index == 4


def test_render_analysis_contents() -> None:
    text = render_analysis(analyze_lines(LOG))
    assert "Lines analyzed: 8" in text
    assert "Error templates" in text and "First error seen (line 5)" in text
    assert "Sample lines" in text


def test_render_redacts_secrets() -> None:
    secret = "ghp_" + "c" * 30
    text = render_analysis(analyze_lines([f"ERROR auth failed for token {secret}"]))
    assert secret not in text


def test_empty_and_blank_lines() -> None:
    result = analyze_lines(["", "   ", "\n"])
    assert result.total_lines == 0 and result.clusters == []
    assert result.first_error() is None


def test_long_lines_are_cut() -> None:
    result = analyze_lines(["word " * 5000])
    assert len(result.clusters[0].first_line) <= 2000


def test_read_log_lines_roots_and_cap(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "p"
    root.mkdir()
    (root / "a.log").write_text("\n".join(LOG))
    (tmp_path / "out.log").write_text("x")
    lines, truncated = read_log_lines(str(root / "a.log"), [root])
    assert len(lines) == 8 and not truncated
    with pytest.raises(PathAccessError):
        read_log_lines(str(tmp_path / "out.log"), [root])
    monkeypatch.setattr("dumbledore.tools.logs.MAX_LOG_BYTES", 100)
    lines, truncated = read_log_lines(str(root / "a.log"), [root])
    assert truncated and len(lines) < 8


@pytest.mark.parametrize(
    "bad", ["; rm -rf /", "a b", "$(id)", "x|y", "-f", "--output=x", "", "a\nb"]
)
def test_unit_validation_rejects(bad: str) -> None:
    with pytest.raises(JournalError):
        validate_unit(bad)


def test_unit_validation_accepts() -> None:
    assert validate_unit("sshd.service") == "sshd.service"
    assert validate_unit("user@1000.service")


@pytest.mark.parametrize("bad", ["--follow", "1h; ls", "$(x)", "", "a" * 50])
def test_since_validation_rejects(bad: str) -> None:
    with pytest.raises(JournalError):
        validate_since(bad)


def test_read_journal_rejects_before_running() -> None:
    with pytest.raises(JournalError):
        asyncio.run(read_journal("; rm -rf /"))


def test_tool_needs_one_source() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        AnalyzeLogArgs()
    with pytest.raises(ValidationError):
        AnalyzeLogArgs(path="a", journal_unit="b")


def test_tool_with_llm_sends_summary_not_raw_log(tmp_path: Path) -> None:
    seen: list[str] = []

    class LLM:
        async def chat(self, messages, **kw) -> str:
            seen.append(messages[-1]["content"])
            return "the database is down"

    (tmp_path / "a.log").write_text("\n".join(LOG))
    tool = AnalyzeLogTool(LLM(), [tmp_path])
    res = asyncio.run(tool.run(AnalyzeLogArgs(path=str(tmp_path / "a.log"))))
    assert res.ok and "the database is down" in res.output
    assert "91ab33ff02" not in seen[0]  # only a few samples, not the whole log


def test_tool_refuses_outside_roots(tmp_path: Path) -> None:
    root = tmp_path / "p"
    root.mkdir()
    (tmp_path / "out.log").write_text("x")
    tool = AnalyzeLogTool(None, [root])
    res = asyncio.run(tool.run(AnalyzeLogArgs(path=str(tmp_path / "out.log"))))
    assert not res.ok
