from __future__ import annotations

import builtins
import sys
import types
from pathlib import Path
from typing import ClassVar

import pytest
from audio_fixtures import tone

from dumbledore.voice.audio import AudioError, write_wav
from dumbledore.voice.stt import (
    WhisperTranscriber,
    clean_transcript,
    download_whisper_model,
    transcribe_file,
)


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("  hello   world \n", "hello world"),
        ("Thank you.", ""),
        ("you", ""),
        ("", ""),
        ("Thank you for the help", "Thank you for the help"),
    ],
)
def test_clean_transcript(raw: str, clean: str) -> None:
    assert clean_transcript(raw) == clean


def test_too_short_audio_is_empty_without_loading_model() -> None:
    t = WhisperTranscriber()
    assert t.transcribe(b"\x00\x00" * 100) == ""
    assert t._model is None


class FakeSeg:
    def __init__(self, text: str) -> None:
        self.text = text


class FakeModel:
    calls: ClassVar[list[dict]] = []

    def __init__(self, name: str, **kw) -> None:
        FakeModel.calls.append({"name": name, **kw})

    def transcribe(self, audio, **kw):
        return [FakeSeg(" open the "), FakeSeg("logs")], None


def install_fake_whisper(monkeypatch) -> None:
    pytest.importorskip("numpy")
    mod = types.ModuleType("faster_whisper")
    mod.WhisperModel = FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", mod)


def test_transcribes_with_a_fake_model(monkeypatch) -> None:
    install_fake_whisper(monkeypatch)
    FakeModel.calls.clear()
    t = WhisperTranscriber("tiny.en")
    assert t.transcribe(tone(1000)) == "open the logs"
    t.transcribe(tone(1000))
    assert len(FakeModel.calls) == 1  # model is loaded once
    assert FakeModel.calls[0]["local_files_only"] is True  # never downloads silently


def test_transcribe_file(tmp_path: Path, monkeypatch) -> None:
    install_fake_whisper(monkeypatch)
    write_wav(tmp_path / "a.wav", tone(800))
    assert transcribe_file(WhisperTranscriber(), tmp_path / "a.wav") == "open the logs"


def test_missing_extra_is_explained(monkeypatch) -> None:
    real = builtins.__import__

    def fake(name, *a, **k):
        if name.startswith("faster_whisper"):
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    monkeypatch.delitem(sys.modules, "faster_whisper", raising=False)
    pytest.importorskip("numpy")
    with pytest.raises(AudioError, match="-m pip install sounddevice"):
        WhisperTranscriber().transcribe(tone(1000))
    with pytest.raises(AudioError, match="-m pip install sounddevice"):
        download_whisper_model("base.en")


def test_model_load_failure_points_to_setup(monkeypatch) -> None:
    mod = types.ModuleType("faster_whisper")

    def boom(*a, **k):
        raise RuntimeError("not in cache")

    mod.WhisperModel = boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", mod)
    pytest.importorskip("numpy")
    with pytest.raises(AudioError, match="voice setup"):
        WhisperTranscriber().transcribe(tone(1000))


def test_download_uses_given_name(monkeypatch) -> None:
    seen: list[str] = []
    pkg = types.ModuleType("faster_whisper")
    utils = types.ModuleType("faster_whisper.utils")
    utils.download_model = lambda name: seen.append(name) or "/cache/x"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", pkg)
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", utils)
    assert download_whisper_model("base.en") == "/cache/x" and seen == ["base.en"]
