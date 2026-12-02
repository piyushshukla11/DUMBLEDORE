from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from dumbledore import cli
from dumbledore.agent.prompts import CODE_WORKFLOW, code_prompt
from dumbledore.cli import app
from dumbledore.llm import LLMClient

runner = CliRunner()


def test_the_prompt_carries_the_method_and_the_task() -> None:
    text = code_prompt("handle empty strings in parse_date")
    assert CODE_WORKFLOW in text and "Task: handle empty strings in parse_date" in text
    assert "First run run_tests" not in text
    fixing = code_prompt("", fix_tests=True)
    assert "First run run_tests" in fixing and "make the failing tests pass" in fixing


def test_the_method_keeps_the_agent_honest() -> None:
    for rule in (
        "apply_patch",
        "run_tests",
        "Never edit a test",
        "three failed rounds",
        "repo_map",
    ):
        assert rule in CODE_WORKFLOW


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "proj"
    root.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setenv("DUMBLEDORE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DUMBLEDORE_ALLOWED_ROOTS", str(root))
    monkeypatch.setenv("DUMBLEDORE_CONFIG_FILE", str(tmp_path / "none.toml"))
    return root


def fake_model(monkeypatch, replies: list[dict], seen: list[dict]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        content = json.dumps(replies.pop(0))
        return httpx.Response(
            200, json={"choices": [{"message": {"content": content}}]}
        )

    monkeypatch.setattr(
        cli,
        "_make_client",
        lambda s: LLMClient(
            s.base_url, s.model, transport=httpx.MockTransport(handler)
        ),
    )


def test_code_needs_a_task_or_fix_tests(env: Path) -> None:
    assert runner.invoke(app, ["code"]).exit_code == 1


def test_code_runs_the_agent_with_the_method_and_a_bigger_budget(
    env: Path, monkeypatch
) -> None:
    (env / "a.py").write_text("def f():\n    return 1\n")
    seen: list[dict] = []
    edits = [{"old": "return 1", "new": "return 2"}]
    fake_model(
        monkeypatch,
        [
            {"tool": "apply_patch", "args": {"path": "a.py", "edits": edits}},
            {"answer": "Changed f to return 2."},
        ],
        seen,
    )
    res = runner.invoke(app, ["code", "make f return 2"], input="y\n")
    assert res.exit_code == 0, res.stdout
    assert "Changed f to return 2." in res.stdout
    assert (
        "-    return 1" in res.stdout and "+    return 2" in res.stdout
    )  # the diff was shown
    assert (env / "a.py").read_text() == "def f():\n    return 2\n"
    assert "Task: make f return 2" in seen[0]["messages"][1]["content"]


def test_declining_the_diff_leaves_the_file_alone(env: Path, monkeypatch) -> None:
    (env / "a.py").write_text("x = 1\n")
    edits = [{"old": "x = 1", "new": "x = 2"}]
    fake_model(
        monkeypatch,
        [
            {"tool": "apply_patch", "args": {"path": "a.py", "edits": edits}},
            {"answer": "Not changed."},
        ],
        [],
    )
    res = runner.invoke(app, ["code", "set x to 2"], input="n\n")
    assert res.exit_code == 0 and (env / "a.py").read_text() == "x = 1\n"


def test_fix_tests_mode_and_failures(env: Path, monkeypatch) -> None:
    seen: list[dict] = []
    fake_model(monkeypatch, [{"answer": "All tests pass."}], seen)
    assert runner.invoke(app, ["code", "--fix-tests"]).exit_code == 0
    assert "First run run_tests" in seen[0]["messages"][1]["content"]

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    monkeypatch.setattr(
        cli,
        "_make_client",
        lambda s: LLMClient(s.base_url, s.model, transport=httpx.MockTransport(down)),
    )
    res = runner.invoke(app, ["code", "anything"])
    assert res.exit_code == 1 and "ollama serve" in res.stdout.replace("\n", "")
