from __future__ import annotations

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
            json={"choices": [{"message": {"content": "42"}}]},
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
    assert "Could not connect to Ollama" in fail_result.stdout
