from __future__ import annotations

from pathlib import Path

import pytest

from dumbledore.config import Settings
from dumbledore.voice.stt import word_errors


@pytest.mark.parametrize(
    ("said", "heard", "expected"),
    [
        ("Open the Brave browser.", "open the brave browser", (0, 4)),
        ("Open the Brave browser.", "open the room", (2, 4)),
        ("Make a text file called notes.", "make it 6 times", (5, 6)),
        ("a b", "a x b", (1, 2)),
        ("hello", "", (1, 1)),
    ],
)
def test_word_errors(said: str, heard: str, expected: tuple[int, int]) -> None:
    assert word_errors(said, heard) == expected


def test_the_word_list_becomes_a_short_hint(tmp_path: Path) -> None:
    from dumbledore.cli import speech_prompt

    settings = Settings(data_dir=tmp_path, speech_words=["Dumbledore", " Brave ", ""])
    assert speech_prompt(settings) == "Dumbledore, Brave."
    assert speech_prompt(Settings(data_dir=tmp_path, speech_words=[])) is None


def test_the_microphone_can_be_chosen(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DUMBLEDORE_MIC_DEVICE", "Digital Microphone")
    from dumbledore.config import load_settings

    settings = load_settings(tmp_path / "none.toml")
    assert settings.mic_device == "Digital Microphone"
    assert "Brave" in settings.speech_words


def test_test_hearing_reports_per_setup(tmp_path: Path, monkeypatch) -> None:
    from audio_fixtures import noise, tone
    from typer.testing import CliRunner

    from dumbledore import cli
    from dumbledore.voice.audio import split_frames

    class Mic:
        def __init__(self, device=None) -> None:
            self.device = device
            opened.append(device)

        def __enter__(self):
            return self

        def __exit__(self, *a) -> None:
            return None

        def frames(self):
            for _ in cli.HEARING_SENTENCES:
                yield from split_frames(noise(300) + tone(900) + noise(1500))

    class Hears:
        def __init__(self, model, prompt=None, **kw) -> None:
            self.prompt = prompt

        def transcribe(self, pcm: bytes) -> str:
            return (
                "open the brave browser" if self.prompt == "Dumbledore, Brave." else "x"
            )

    opened: list = []
    monkeypatch.setattr(cli, "MicSource", Mic)
    monkeypatch.setattr(cli, "WhisperTranscriber", Hears)
    monkeypatch.setenv("DUMBLEDORE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DUMBLEDORE_CONFIG_FILE", str(tmp_path / "c.toml"))
    (tmp_path / "c.toml").write_text('speech_words = ["Dumbledore", "Brave"]\n')
    result = CliRunner().invoke(
        cli.app, ["voice", "test-hearing", "--device", "Digital"]
    )
    assert result.exit_code == 0, result.output
    assert opened == ["Digital"]
    assert "Words heard wrong:" in result.output
    assert "as set up: 'open the brave browser'" in result.output
    assert "without the word list: 'x'" in result.output
