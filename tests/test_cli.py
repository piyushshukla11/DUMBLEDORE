from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from dumbledore import __version__
from dumbledore.cli import app
from dumbledore.config import Settings
from dumbledore.llm import LLMClient

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_doctor_down(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.setattr(
        "dumbledore.cli._make_client",
        lambda settings: LLMClient(
            base_url=settings.base_url,
            model=settings.model,
            transport=httpx.MockTransport(handler),
        ),
    )

    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 1
    assert "not reachable" in result.stdout


def test_doctor_missing_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"id": "llama3.2:latest"}]})

    monkeypatch.setattr(
        "dumbledore.cli.load_settings",
        lambda: Settings(model="qwen2.5:7b"),
    )
    monkeypatch.setattr(
        "dumbledore.cli._make_client",
        lambda settings: LLMClient(
            base_url=settings.base_url,
            model=settings.model,
            transport=httpx.MockTransport(handler),
        ),
    )

    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 1
    assert "not installed" in result.stdout
    assert "ollama pull qwen2.5:7b" in result.stdout


def test_doctor_ready_and_untagged_latest(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"id": "llama3.2:latest"}]})

    monkeypatch.setattr(
        "dumbledore.cli.load_settings",
        lambda: Settings(model="llama3.2"),
    )
    monkeypatch.setattr(
        "dumbledore.cli._make_client",
        lambda settings: LLMClient(
            base_url=settings.base_url,
            model=settings.model,
            transport=httpx.MockTransport(handler),
        ),
    )

    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "ready" in result.stdout


def test_ask_success_and_connection_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps({"answer": "42"})}}]},
        )

    monkeypatch.setattr(
        "dumbledore.cli._make_client",
        lambda settings: LLMClient(
            base_url=settings.base_url,
            model=settings.model,
            transport=httpx.MockTransport(ok_handler),
        ),
    )

    ok_result = runner.invoke(app, ["ask", "answer?"])
    assert ok_result.exit_code == 0
    assert "42" in ok_result.stdout

    def fail_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    monkeypatch.setattr(
        "dumbledore.cli._make_client",
        lambda settings: LLMClient(
            base_url=settings.base_url,
            model=settings.model,
            transport=httpx.MockTransport(fail_handler),
        ),
    )

    fail_result = runner.invoke(app, ["ask", "answer?"])
    assert fail_result.exit_code == 1
    assert "Could not connect to the model server" in fail_result.stdout


def test_ask_shows_tool_events_and_command_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = tmp_path / "info.txt"
    sample.write_text("alpha", encoding="utf-8")
    cmd = f'"{sys.executable}" -c "print(\'cli_ok\')"'

    scripted = [
        json.dumps({"tool": "read_file", "args": {"path": str(sample)}}),
        json.dumps({"tool": "run_command", "args": {"command": cmd}}),
        json.dumps({"answer": "Finished both steps."}),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        reply = scripted.pop(0)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": reply}}]},
        )

    monkeypatch.setattr(
        "dumbledore.cli.load_settings",
        lambda: Settings(allowed_roots=[tmp_path]),
    )
    monkeypatch.setattr(
        "dumbledore.cli._make_client",
        lambda settings: LLMClient(
            base_url=settings.base_url,
            model=settings.model,
            transport=httpx.MockTransport(handler),
        ),
    )

    result = runner.invoke(app, ["ask", "check file and run"], input="y\n")
    assert result.exit_code == 0
    assert "read_file" in result.stdout
    assert "allowed" in result.stdout
    assert "Proposed command" in result.stdout
    assert "cli_ok" in result.stdout
    assert "approved" in result.stdout
    assert "Finished both steps." in result.stdout


def test_ask_denied_command_via_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "denied.txt"
    cmd = f"\"{sys.executable}\" -c \"open({str(marker)!r}, 'w').write('no')\""
    scripted = [
        json.dumps({"tool": "run_command", "args": {"command": cmd}}),
        json.dumps({"answer": "Did not run it."}),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        reply = scripted.pop(0)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": reply}}]},
        )

    monkeypatch.setattr(
        "dumbledore.cli._make_client",
        lambda settings: LLMClient(
            base_url=settings.base_url,
            model=settings.model,
            transport=httpx.MockTransport(handler),
        ),
    )

    result = runner.invoke(app, ["ask", "create file"], input="n\n")
    assert result.exit_code == 0
    assert marker.exists() is False
    assert "Proposed command" in result.stdout
    assert "denied" in result.stdout
    assert "Did not run it." in result.stdout


def test_doctor_lists_extra_checks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"id": "qwen2.5:7b"}]})

    monkeypatch.setenv("DUMBLEDORE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(
        "dumbledore.cli._make_client",
        lambda settings: LLMClient(
            base_url=settings.base_url,
            model=settings.model,
            transport=httpx.MockTransport(handler),
        ),
    )
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "Search embeddings" in result.stdout and "Shell hook" in result.stdout
    assert "ollama pull nomic-embed-text" in result.stdout
