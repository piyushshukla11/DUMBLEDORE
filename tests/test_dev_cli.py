from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from dumbledore.cli import app
from dumbledore.llm import LLMClient
from dumbledore.store.action_log import ActionLog
from dumbledore.tools.files import WriteFileArgs, WriteFileTool

runner = CliRunner()


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "proj"
    root.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setenv("DUMBLEDORE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DUMBLEDORE_ALLOWED_ROOTS", str(root))
    monkeypatch.setenv("DUMBLEDORE_CONFIG_FILE", str(tmp_path / "none.toml"))
    return root


def _fake_model(monkeypatch: pytest.MonkeyPatch, reply: str = "a summary") -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = {"choices": [{"message": {"content": reply}}]}
        return httpx.Response(200, json=body)

    monkeypatch.setattr(
        "dumbledore.cli._make_client",
        lambda s: LLMClient(
            base_url=s.base_url, model=s.model, transport=httpx.MockTransport(handler)
        ),
    )


def _make_write(project: Path, tmp_path: Path) -> int:
    import asyncio

    data = tmp_path / "data"
    tool = WriteFileTool([project], data)
    result = asyncio.run(
        tool.run(WriteFileArgs(path=str(project / "n.txt"), content="hi"))
    )
    return ActionLog(data).record(
        tool="write_file",
        args={"path": "n.txt"},
        risk="write",
        decision="ask",
        approved=True,
        ok=True,
        summary=result.output,
        undo=result.undo,
    )


def test_log_empty(project: Path) -> None:
    out = runner.invoke(app, ["log"])
    assert out.exit_code == 0 and "No actions" in out.stdout


def test_log_and_undo_roundtrip(project: Path, tmp_path: Path) -> None:
    rid = _make_write(project, tmp_path)
    shown = runner.invoke(app, ["log", "--tool", "write_file"])
    assert f"#{rid}" in shown.stdout and "undo available" in shown.stdout
    undone = runner.invoke(app, ["undo", str(rid)])
    assert undone.exit_code == 0 and not (project / "n.txt").exists()
    again = runner.invoke(app, ["undo", str(rid)])
    assert again.exit_code == 1 and "already undone" in again.stdout


def test_undo_refuses_changed_file(project: Path, tmp_path: Path) -> None:
    rid = _make_write(project, tmp_path)
    (project / "n.txt").write_text("edited")
    res = runner.invoke(app, ["undo", str(rid)])
    assert res.exit_code == 1 and "changed" in res.stdout
    assert (project / "n.txt").read_text() == "edited"


def test_log_bad_since(project: Path) -> None:
    assert runner.invoke(app, ["log", "--since", "soon"]).exit_code == 1


def test_summarize_cli(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (project / "a.txt").write_text("hello there")
    _fake_model(monkeypatch, "short version")
    res = runner.invoke(app, ["summarize", "a.txt", "--focus", "greeting"])
    assert res.exit_code == 0 and "short version" in res.stdout


def test_summarize_refuses_outside_roots(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "secret.txt").write_text("x")
    _fake_model(monkeypatch)
    res = runner.invoke(app, ["summarize", str(tmp_path / "secret.txt")])
    assert res.exit_code == 1 and "outside allowed" in res.stdout


def test_logs_cli_file(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (project / "app.log").write_text(
        "\n".join(f"ERROR cannot reach host-{i} after {i} tries" for i in range(5))
    )
    _fake_model(monkeypatch, "network problem")
    res = runner.invoke(app, ["logs", "app.log"])
    assert res.exit_code == 0
    assert "First error seen" in res.stdout and "network problem" in res.stdout


def test_logs_cli_rejects_bad_unit_and_missing_args(project: Path) -> None:
    assert runner.invoke(app, ["logs", "--journal", "; rm -rf /"]).exit_code == 1
    assert runner.invoke(app, ["logs"]).exit_code == 1


def test_logs_cli_works_without_model(project: Path) -> None:
    (project / "a.log").write_text("ERROR boom 1\nERROR boom 2\n")
    res = runner.invoke(app, ["logs", "a.log"])
    assert res.exit_code == 0 and "model unavailable" in res.stdout


def test_commit_msg_outside_git(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_model(monkeypatch)
    res = runner.invoke(app, ["commit-msg"])
    assert res.exit_code == 1


def test_args_json_never_holds_file_content(project: Path, tmp_path: Path) -> None:
    log = ActionLog(tmp_path / "data")
    log.record(
        tool="write_file",
        args={"path": "a", "content": "line\n" * 1000},
        risk="write",
        decision="ask",
        approved=True,
        ok=True,
    )
    stored = json.loads(log.list()[0].args_json)
    assert len(stored["content"]) <= 200
