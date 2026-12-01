from __future__ import annotations

import json
import stat
import tomllib
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from dumbledore.cli import app
from dumbledore.llm import LLMClient
from dumbledore.onboarding import STARTER_CONFIG, PullProgress, write_starter_config

runner = CliRunner()


def test_starter_config_is_valid_toml_and_all_commented() -> None:
    assert tomllib.loads(STARTER_CONFIG) == {}  # nothing active until the user edits it


def test_write_starter_config_is_private_and_never_overwrites(tmp_path: Path) -> None:
    path = tmp_path / "conf" / "config.toml"
    assert write_starter_config(path) is True
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    path.write_text('model = "mine"\n')
    assert write_starter_config(path) is False
    assert path.read_text() == 'model = "mine"\n'


def test_pull_progress_prints_sparingly() -> None:
    p = PullProgress()
    lines = [
        p.line({"status": "pulling manifest"}),
        p.line({"status": "pulling manifest"}),
        p.line({"status": "downloading", "total": 1000, "completed": 10}),
        p.line({"status": "downloading", "total": 1000, "completed": 50}),
        p.line({"status": "downloading", "total": 1000, "completed": 520}),
        p.line({"status": "success"}),
    ]
    assert lines == [
        "pulling manifest",
        None,
        "downloading: 0%",
        None,
        "downloading: 50%",
        "success",
    ]


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DUMBLEDORE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DUMBLEDORE_ALLOWED_ROOTS", str(tmp_path))
    monkeypatch.setenv("DUMBLEDORE_CONFIG_FILE", str(tmp_path / "conf" / "config.toml"))
    return tmp_path


def fake_ollama(monkeypatch, installed: list[str], pulled: list[str]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": m} for m in installed]})
        if request.url.path == "/api/pull":
            name = json.loads(request.content)["model"]
            pulled.append(name)
            return httpx.Response(200, content='{"status":"success"}\n')
        return httpx.Response(404)

    monkeypatch.setattr(
        "dumbledore.cli._make_client",
        lambda s: LLMClient(
            s.base_url, s.model, transport=httpx.MockTransport(handler)
        ),
    )


def test_init_pulls_missing_models_and_writes_config(env: Path, monkeypatch) -> None:
    pulled: list[str] = []
    fake_ollama(monkeypatch, [], pulled)
    res = runner.invoke(app, ["init", "--yes"])
    assert res.exit_code == 0, res.stdout
    assert pulled == ["qwen2.5:7b", "nomic-embed-text"]
    assert (env / "conf" / "config.toml").is_file() and "All set" in res.stdout


def test_init_can_decline_downloads(env: Path, monkeypatch) -> None:
    pulled: list[str] = []
    fake_ollama(monkeypatch, [], pulled)
    res = runner.invoke(app, ["init"], input="n\nn\nn\n")
    assert res.exit_code == 0 and pulled == []
    assert not (env / "conf" / "config.toml").exists()


def test_init_when_everything_is_installed(env: Path, monkeypatch) -> None:
    pulled: list[str] = []
    fake_ollama(monkeypatch, ["qwen2.5:7b", "nomic-embed-text:latest"], pulled)
    res = runner.invoke(app, ["init", "--yes"])
    assert res.exit_code == 0 and pulled == []


def test_init_without_ollama_explains_how_to_start_it(env: Path, monkeypatch) -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    monkeypatch.setattr(
        "dumbledore.cli._make_client",
        lambda s: LLMClient(s.base_url, s.model, transport=httpx.MockTransport(down)),
    )
    res = runner.invoke(app, ["init", "--yes"])
    assert (
        res.exit_code == 1
        and "ollama serve" in res.stdout
        and "ollama.com" in res.stdout
    )
