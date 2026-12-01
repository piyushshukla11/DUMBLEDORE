from __future__ import annotations

from pathlib import Path

import pytest

from dumbledore.config import DEFAULT_BASE_URL, DEFAULT_MODEL, load_settings


def test_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    for var in (
        "DUMBLEDORE_MODEL",
        "DUMBLEDORE_BASE_URL",
        "DUMBLEDORE_DATA_DIR",
        "DUMBLEDORE_CONFIG_FILE",
        "DUMBLEDORE_TIMEOUT",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = load_settings()
    assert settings.model == DEFAULT_MODEL
    assert settings.base_url == DEFAULT_BASE_URL
    assert settings.data_dir == tmp_path / ".local" / "share" / "dumbledore"
    assert settings.config_file == tmp_path / ".config" / "dumbledore" / "config.toml"
    assert settings.allowed_roots == [Path.cwd().resolve()]


def test_default_allowed_roots_refuses_home_and_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DUMBLEDORE_ALLOWED_ROOTS", raising=False)
    assert load_settings().allowed_roots == []

    monkeypatch.chdir(Path("/"))
    assert load_settings().allowed_roots == []


def test_load_from_toml_and_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        'model = "llama3.2:3b"\n'
        'base_url = "http://localhost:11434/v1/"\n'
        f'data_dir = "{tmp_path / "data"}"\n'
        "timeout = 30\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DUMBLEDORE_CONFIG_FILE", str(cfg))
    monkeypatch.setenv("DUMBLEDORE_MODEL", "qwen2.5:14b")
    monkeypatch.setenv("DUMBLEDORE_ALLOWED_ROOTS", f"{tmp_path}:/tmp")

    settings = load_settings()
    assert settings.model == "qwen2.5:14b"
    assert settings.base_url == "http://localhost:11434/v1"
    assert settings.data_dir == tmp_path / "data"
    assert settings.config_file == cfg
    assert settings.allowed_roots == [tmp_path.resolve(), Path("/tmp").resolve()]
    assert settings.timeout == 30.0
