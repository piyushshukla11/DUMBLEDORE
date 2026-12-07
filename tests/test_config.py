from __future__ import annotations

from pathlib import Path

import pytest

from dumbledore.config import DEFAULT_BASE_URL, DEFAULT_MODEL, Settings, load_settings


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


def test_voice_settings_defaults_and_env(monkeypatch) -> None:
    monkeypatch.setenv("DUMBLEDORE_CONFIG_FILE", "/nonexistent.toml")
    monkeypatch.delenv("DUMBLEDORE_WAKE_WORD", raising=False)
    base = load_settings()
    assert base.wake_word == "hey_jarvis" and base.speak_replies is False
    assert base.piper_model is None and base.silence_ms == 700
    monkeypatch.setenv("DUMBLEDORE_WAKE_WORD", "alexa")
    monkeypatch.setenv("DUMBLEDORE_PIPER_MODEL", "~/voices/en.onnx")
    monkeypatch.setenv("DUMBLEDORE_SPEAK_REPLIES", "true")
    tuned = load_settings()
    assert tuned.wake_word == "alexa" and tuned.speak_replies is True
    assert tuned.piper_model is not None and "~" not in str(tuned.piper_model)


def test_voice_settings_reject_bad_values() -> None:
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings(wake_threshold=0)
    with pytest.raises(ValidationError):
        Settings(silence_ms=10)


def test_follow_up_window_setting(monkeypatch) -> None:
    assert Settings().follow_up_seconds == 6.0
    assert Settings(follow_up_seconds=0).follow_up_seconds == 0
    with pytest.raises(ValueError):
        Settings(follow_up_seconds=-1)


def test_speed_settings() -> None:
    s = Settings()
    assert s.ack_after_seconds == 1.5 and s.keep_model_loaded_minutes == 30.0
    assert Settings(keep_model_loaded_minutes=0).keep_model_loaded_minutes == 0


def test_stay_active_settings() -> None:
    s = Settings()
    assert s.stay_active is True and s.session_timeout_minutes == 0
    assert Settings(stay_active=False).stay_active is False
