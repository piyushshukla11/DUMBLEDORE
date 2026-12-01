from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from dumbledore.cli import app
from dumbledore.config import Settings
from dumbledore.env.history import append_history
from dumbledore.llm import LLMClient

runner = CliRunner()


def test_fix_empty_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "dumbledore.cli.load_settings",
        lambda: Settings(data_dir=tmp_path),
    )
    result = runner.invoke(app, ["fix"])
    assert result.exit_code == 0
    assert "No failed command found" in result.stdout


def test_fix_proposes_and_runs_approved_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    append_history(
        tmp_path,
        command="python3 missing.py",
        exit_code=2,
        cwd=str(tmp_path),
        output="No such file or directory",
    )
    cmd = f'"{sys.executable}" -c "print(\'fixed\')"'
    scripted = [
        json.dumps({"tool": "run_command", "args": {"command": cmd}}),
        json.dumps({"answer": "Verified fix."}),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": scripted.pop(0)}}]},
        )

    monkeypatch.setattr(
        "dumbledore.cli.load_settings",
        lambda: Settings(data_dir=tmp_path, allowed_roots=[tmp_path]),
    )
    monkeypatch.setattr(
        "dumbledore.cli._make_client",
        lambda settings: LLMClient(
            base_url=settings.base_url,
            model=settings.model,
            transport=httpx.MockTransport(handler),
        ),
    )

    result = runner.invoke(app, ["fix"], input="y\n")
    assert result.exit_code == 0
    assert "Proposed command" in result.stdout
    assert "approved" in result.stdout
    assert "Verified fix." in result.stdout


def test_fix_blocks_dangerous_proposed_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    append_history(
        tmp_path,
        command="make build",
        exit_code=1,
        cwd=str(tmp_path),
        output="build failed",
    )
    marker = tmp_path / "should_not_exist"
    dangerous_cmd = f"rm -rf /; touch {marker}"
    scripted = [
        json.dumps({"tool": "run_command", "args": {"command": dangerous_cmd}}),
        json.dumps({"answer": "Refused dangerous fix."}),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": scripted.pop(0)}}]},
        )

    monkeypatch.setattr(
        "dumbledore.cli.load_settings",
        lambda: Settings(data_dir=tmp_path, allowed_roots=[tmp_path]),
    )
    monkeypatch.setattr(
        "dumbledore.cli._make_client",
        lambda settings: LLMClient(
            base_url=settings.base_url,
            model=settings.model,
            transport=httpx.MockTransport(handler),
        ),
    )

    result = runner.invoke(app, ["fix"], input="y\n")
    assert result.exit_code == 0
    assert marker.exists() is False
    assert "denied" in result.stdout
    assert "Refused dangerous fix." in result.stdout
