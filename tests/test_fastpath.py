from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from dumbledore import cli
from dumbledore.agent.fastpath import match_fast_path


@pytest.mark.parametrize(
    ("request_text", "tool"),
    [
        ("git status", "git_status"),
        ("Status?", "git_status"),
        ("what branch am I on?", "git_status"),
        ("is my tree clean", "git_status"),
        ("git diff", "git_diff"),
        ("show me the diff", "git_diff"),
        ("git diff --staged", "git_diff"),
        ("recent commits", "git_log"),
        ("last 5 commits", "git_log"),
        ("ls", "list_dir"),
        ("list files", "list_dir"),
        ("what files are in this folder?", "list_dir"),
        ("ls src", "list_dir"),
        ("list the files in src/dumbledore", "list_dir"),
        ("read notes.txt", "read_file"),
        ("cat src/a.py", "read_file"),
        ("my reminders", "list_reminders"),
        ("remind me to call mom tomorrow at 9am", "add_reminder"),
    ],
)
def test_plain_requests_match_one_tool(request_text: str, tool: str) -> None:
    found = match_fast_path(request_text)
    assert found is not None and found.tool == tool


@pytest.mark.parametrize(
    "request_text",
    [
        "read README and summarize it",
        "read README",  # no extension: the model can find the right file
        "show me why the tests fail",
        "what changed in the auth module?",
        "list files and delete the old ones",
        "ls -la",
        "cat -n a.py",
        "remind me",
        "remind me to think about it",
        "git status && rm -rf /",
        "what is in the diff of the parser and is it safe?",
        "hello",
        "refactor everything",
        "",
        "x" * 500,
        "git status\nrm -rf /",
    ],
)
def test_anything_with_extra_words_goes_to_the_model(request_text: str) -> None:
    assert match_fast_path(request_text) is None


def test_the_staged_diff_wins_over_the_plain_diff() -> None:
    assert match_fast_path("git diff --staged").args["staged"] is True
    assert match_fast_path("git diff").args["staged"] is False


def test_last_n_commits_is_capped() -> None:
    assert match_fast_path("last 99 commits").args["limit"] == 50
    assert match_fast_path("last 0 commits").args["limit"] == 1


def test_a_path_never_starts_a_flag() -> None:
    assert match_fast_path("ls --all") is None
    assert match_fast_path("read -rf.txt") is None


@pytest.fixture
def repo(tmp_path: Path, monkeypatch) -> Path:
    env = {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"}
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=tmp_path, check=True)
    (tmp_path / "notes.txt").write_text("buy milk\n")
    (tmp_path / "other.txt").write_text("x\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DUMBLEDORE_CONFIG_FILE", str(tmp_path / "none.toml"))
    monkeypatch.setenv("DUMBLEDORE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DUMBLEDORE_ALLOWED_ROOTS", str(tmp_path))
    return tmp_path


def _no_model(monkeypatch) -> None:
    def refuse(settings):
        raise AssertionError("the model must not be used")

    monkeypatch.setattr("dumbledore.cli._make_client", refuse)


def test_plain_requests_are_answered_with_no_model_at_all(
    repo: Path, monkeypatch
) -> None:
    _no_model(monkeypatch)
    runner = CliRunner()
    out = runner.invoke(cli.app, ["ask", "read notes.txt"])
    assert out.exit_code == 0, out.output
    assert "buy milk" in out.stdout and "no model needed" in out.stdout
    out = runner.invoke(cli.app, ["ask", "ls"])
    assert "notes.txt" in out.stdout and "other.txt" in out.stdout
    out = runner.invoke(cli.app, ["ask", "git status"])
    assert out.exit_code == 0 and "main" in out.stdout


def test_the_normal_path_rules_still_apply_to_a_fast_path(
    repo: Path, monkeypatch
) -> None:
    _no_model(monkeypatch)
    out = CliRunner().invoke(cli.app, ["ask", "cat /etc/passwd"])
    assert "root:" not in out.stdout
    secret = repo.parent / "outside.txt"
    secret.write_text("TOP-SECRET")
    out = CliRunner().invoke(cli.app, ["ask", f"cat {secret}"])
    assert "TOP-SECRET" not in out.stdout
    assert "did not work" in out.stdout or "outside" in out.stdout.lower()


def test_a_fast_reminder_still_asks_before_saving(repo: Path, monkeypatch) -> None:
    _no_model(monkeypatch)
    runner = CliRunner()
    declined = runner.invoke(
        cli.app, ["ask", "remind me to call mom tomorrow at 9am"], input="n\n"
    )
    assert "Run this action?" in declined.stdout
    from dumbledore.store.commitments import CommitmentStore

    assert CommitmentStore(repo / "data").list() == []
    accepted = runner.invoke(
        cli.app, ["ask", "remind me to call mom tomorrow at 9am"], input="y\n"
    )
    assert "Saved reminder" in accepted.stdout
    assert [c.text for c in CommitmentStore(repo / "data").list()] == ["call mom"]


def test_the_fast_path_can_be_turned_off(repo: Path, monkeypatch) -> None:
    monkeypatch.setenv("DUMBLEDORE_FAST_PATHS", "false")
    used: list[str] = []

    def refuse(settings):
        used.append("model")
        raise cli.LLMConnectionError("no model here")

    monkeypatch.setattr("dumbledore.cli._make_client", refuse)
    CliRunner().invoke(cli.app, ["ask", "ls"])
    assert used == ["model"]


def test_code_tasks_never_use_a_fast_path(repo: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "dumbledore.cli._make_client",
        lambda s: (_ for _ in ()).throw(cli.LLMConnectionError("no model")),
    )
    out = CliRunner().invoke(cli.app, ["code", "ls"])
    assert "no model needed" not in out.stdout


def test_the_reminder_time_survives_the_round_trip_through_the_tool() -> None:
    from dumbledore.reminders.parse import extract_commitment, parse_when

    request = "remind me to call mom tomorrow at 9am"
    found = match_fast_path(request)
    assert found is not None
    assert parse_when(found.args["when"]) == extract_commitment(request).due
