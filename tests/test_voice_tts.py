from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from dumbledore.voice.audio import AudioError
from dumbledore.voice.tts import (
    EspeakSpeaker,
    NotifySpeaker,
    PiperSpeaker,
    choose_speaker,
    download_voice,
    find_piper,
    speakable,
)


def test_speakable_strips_code_links_markup() -> None:
    text = "Run **this**:\n```bash\nrm -rf /\n```\nsee https://example.com/a?b=1 now"
    out = speakable(text)
    assert "rm -rf" not in out and "https" not in out and "*" not in out
    assert "code omitted" in out and "link" in out


def test_speakable_redacts_and_truncates() -> None:
    secret = "ghp_" + "a" * 30
    assert secret not in speakable(f"token {secret}")
    long = speakable("word " * 500)
    assert len(long) <= 604 and long.endswith("...")
    assert speakable("\x1b[31m\x00") == ""


class Runner:
    def __init__(self, code: int = 0, raises: Exception | None = None) -> None:
        self.calls: list[tuple[list[str], dict]] = []
        self.code = code
        self.raises = raises

    def __call__(self, cmd, **kw):
        self.calls.append((cmd, kw))
        if self.raises:
            raise self.raises
        return subprocess.CompletedProcess(cmd, self.code)


def test_espeak_uses_arg_list_and_double_dash() -> None:
    run = Runner()
    assert EspeakSpeaker("espeak-ng", run).speak("--version; rm -rf /")
    cmd = run.calls[0][0]
    assert cmd[:2] == ["espeak-ng", "--"] and isinstance(cmd, list)


def test_speaker_failures_return_false() -> None:
    assert not EspeakSpeaker("espeak-ng", Runner(code=1)).speak("hi")
    assert not EspeakSpeaker("espeak-ng", Runner(raises=OSError())).speak("hi")
    assert not EspeakSpeaker(
        "espeak-ng", Runner(raises=subprocess.TimeoutExpired("x", 1))
    ).speak("hi")
    assert not EspeakSpeaker("espeak-ng", Runner()).speak("   ")


def test_piper_pipes_text_then_plays_and_cleans_up(tmp_path: Path) -> None:
    run = Runner()
    which = lambda n: f"/bin/{n}" if n == "paplay" else None
    sp = PiperSpeaker(tmp_path / "voice.onnx", which=which, runner=run)
    assert sp.speak("hello there")
    make, play = run.calls
    assert make[0][0] == "piper" and make[1]["input"] == b"hello there"
    assert play[0][0] == "paplay"
    assert not Path(play[0][1]).exists()  # temp wav removed


def test_piper_without_player_or_on_failure(tmp_path: Path) -> None:
    none = lambda n: None
    assert not PiperSpeaker(tmp_path / "v.onnx", which=none, runner=Runner()).speak(
        "hi"
    )
    ok = lambda n: "/bin/aplay" if n == "aplay" else None
    assert not PiperSpeaker(tmp_path / "v.onnx", which=ok, runner=Runner(code=2)).speak(
        "hi"
    )


def test_notify_speaker() -> None:
    seen: list[tuple[str, str]] = []
    assert NotifySpeaker(lambda t, b: seen.append((t, b)) or True).speak("done **now**")
    assert seen == [("Dumbledore", "done now")]


def test_choose_speaker_order(tmp_path: Path) -> None:
    model = tmp_path / "v.onnx"
    model.write_text("x")
    allbin = lambda n: f"/bin/{n}"
    assert choose_speaker(model, allbin)[1] == "piper"
    assert choose_speaker(None, allbin)[1] == "espeak-ng"
    only_espeak = lambda n: "/bin/espeak" if n == "espeak" else None
    assert choose_speaker(None, only_espeak)[1] == "espeak"
    sp, name = choose_speaker(None, lambda n: None)
    assert name == "notification" and isinstance(sp, NotifySpeaker)
    # a configured model that does not exist falls back instead of failing
    assert choose_speaker(tmp_path / "missing.onnx", allbin)[1] == "espeak-ng"


def test_a_downloaded_voice_is_used_without_settings(tmp_path: Path) -> None:
    (tmp_path / "voices").mkdir()
    model = tmp_path / "voices" / "en.onnx"
    model.write_bytes(b"x")
    everything = lambda name: f"/bin/{name}"
    assert choose_speaker(None, everything, data_dir=tmp_path)[1] == "piper"


def test_piper_beside_this_python_is_found() -> None:
    beside = str(Path(sys.executable).with_name("piper"))
    assert find_piper(lambda n: n if n == beside else None) == beside
    assert find_piper(lambda n: None) is None


def test_a_failed_voice_download_is_reported(tmp_path: Path) -> None:
    def fail(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1)

    with pytest.raises(AudioError, match="Could not download"):
        download_voice(tmp_path, runner=fail)


class FakeProc:
    def __init__(self, code: int | None = None) -> None:
        self.code = code
        self.terminated = False

    def poll(self) -> int | None:
        return self.code

    def terminate(self) -> None:
        self.terminated = True
        self.code = -15

    def wait(self, timeout: float | None = None) -> int:
        return self.code if self.code is not None else 0

    def kill(self) -> None:
        self.code = -9


def test_playback_stop_ends_the_sound_and_removes_the_file(tmp_path) -> None:
    from dumbledore.voice.tts import Playback

    wav = tmp_path / "x.wav"
    wav.write_bytes(b"x")
    proc = FakeProc()
    playback = Playback(proc, cleanup=wav)  # type: ignore[arg-type]
    assert not playback.done()
    playback.stop()
    assert proc.terminated and playback.done() and not wav.exists()


def test_espeak_start_returns_a_cancellable_playback() -> None:
    from dumbledore.voice.tts import EspeakSpeaker

    calls: list[list[str]] = []

    def opener(cmd, **_kw):
        calls.append(cmd)
        return FakeProc()

    speaker = EspeakSpeaker("espeak-ng", opener=opener)
    playback = speaker.start("hello `there`")
    assert playback is not None and calls == [["espeak-ng", "--", "hello there"]]
    assert speaker.start("   ") is None


def test_start_gives_nothing_when_the_player_cannot_open() -> None:
    from dumbledore.voice.tts import EspeakSpeaker

    def opener(cmd, **_kw):
        raise OSError("no such program")

    assert EspeakSpeaker("espeak-ng", opener=opener).start("hi") is None
