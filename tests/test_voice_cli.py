from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from audio_fixtures import noise, tone
from typer.testing import CliRunner

from dumbledore import cli
from dumbledore.cli import app
from dumbledore.llm import LLMClient
from dumbledore.voice.audio import FRAME_BYTES, AudioError, split_frames, write_wav

runner = CliRunner()
WAKE = b"\x07" * FRAME_BYTES


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "proj"
    root.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setenv("DUMBLEDORE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DUMBLEDORE_ALLOWED_ROOTS", str(root))
    monkeypatch.setenv("DUMBLEDORE_CONFIG_FILE", str(tmp_path / "none.toml"))
    monkeypatch.delenv("DUMBLEDORE_SPEAK_REPLIES", raising=False)
    return root


def test_status_lists_settings_and_mute(env: Path) -> None:
    out = runner.invoke(app, ["voice", "status"]).stdout
    assert "Wake word: hey_jarvis" in out and "not muted" in out
    runner.invoke(app, ["voice", "mute"])
    assert "MUTED" in runner.invoke(app, ["voice", "status"]).stdout
    runner.invoke(app, ["voice", "unmute"])
    assert "not muted" in runner.invoke(app, ["voice", "status"]).stdout


def test_devices_without_extra(env: Path, monkeypatch) -> None:
    def boom() -> list[str]:
        raise AudioError('Voice needs extra packages: pip install "dumbledore[voice]"')

    monkeypatch.setattr(cli, "list_input_devices", boom)
    res = runner.invoke(app, ["voice", "devices"])
    assert res.exit_code == 1 and "dumbledore[voice]" in res.stdout


def test_transcribe_file(env: Path, monkeypatch) -> None:
    write_wav(env / "a.wav", tone(500))
    seen: dict = {}

    class T:
        def __init__(self, model: str) -> None:
            seen["model"] = model

        def transcribe(self, pcm: bytes) -> str:
            seen["bytes"] = len(pcm)
            return "list the files"

    monkeypatch.setattr(cli, "WhisperTranscriber", T)
    res = runner.invoke(app, ["voice", "transcribe", "a.wav"])
    assert res.exit_code == 0 and "list the files" in res.stdout and seen["bytes"] > 0


def test_transcribe_refuses_outside_roots(env: Path, tmp_path: Path) -> None:
    write_wav(tmp_path / "out.wav", tone(300))
    res = runner.invoke(app, ["voice", "transcribe", str(tmp_path / "out.wav")])
    assert res.exit_code == 1 and "outside allowed" in res.stdout


def test_setup_asks_first(env: Path, monkeypatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        cli, "download_whisper_model", lambda n: calls.append(n) or "/cache"
    )
    monkeypatch.setattr(
        cli, "download_wake_models", lambda: "Wake word models are ready."
    )
    declined = runner.invoke(app, ["voice", "setup"], input="n\n")
    assert declined.exit_code == 1 and calls == []
    ok = runner.invoke(app, ["voice", "setup", "--yes"])
    assert ok.exit_code == 0 and calls == ["base.en"] and "ready" in ok.stdout


def test_say(env: Path, monkeypatch) -> None:
    said: list[str] = []

    class S:
        def speak(self, text: str) -> bool:
            said.append(text)
            return True

    monkeypatch.setattr(cli, "choose_speaker", lambda m, **_: (S(), "fake"))
    assert runner.invoke(app, ["voice", "say", "hello"]).exit_code == 0
    assert said == ["hello"]


class FakeMic:
    def __init__(self, parts: list[bytes]) -> None:
        self.parts = parts

    def __enter__(self):
        return self

    def __exit__(self, *a) -> None:
        pass

    def frames(self):
        for part in self.parts:
            yield from ([WAKE] if part == WAKE else split_frames(part))


class FakeDetector:
    def __init__(self, *a, **k) -> None:
        pass

    def process(self, frame: bytes) -> bool:
        return frame == WAKE

    def reset(self) -> None:
        pass


def fake_model(monkeypatch, tools_seen: list[str], replies: list[dict]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        tools_seen.append(body["messages"][0]["content"])
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(replies.pop(0))}}]},
        )

    monkeypatch.setattr(
        cli,
        "_make_client",
        lambda s: LLMClient(
            s.base_url, s.model, transport=httpx.MockTransport(handler)
        ),
    )
    # The start-up model check would use up a reply meant for the request.
    monkeypatch.setattr(cli, "_check_models", lambda settings, console: None)
    # These tests are about the full agent path, not the question/task router.
    monkeypatch.setenv("DUMBLEDORE_VOICE_ROUTER", "false")


def test_listen_once_end_to_end(env: Path, monkeypatch) -> None:
    seen: list[str] = []
    fake_model(monkeypatch, seen, [{"answer": "It is noon."}])
    monkeypatch.setattr(
        cli,
        "MicSource",
        lambda device=None: FakeMic(
            [noise(500), WAKE, noise(500), tone(900), noise(1500)]
        ),
    )
    monkeypatch.setattr(cli, "OpenWakeWordDetector", FakeDetector)
    monkeypatch.setattr(
        cli,
        "WhisperTranscriber",
        lambda m, **kw: type(
            "T", (), {"transcribe": lambda s, p: "what is the tallest mountain"}
        )(),
    )
    res = runner.invoke(app, ["voice", "listen", "--once"])
    assert res.exit_code == 0
    assert (
        "MIC LIVE" in res.stdout
        and "You said: what is the tallest mountain" in res.stdout
    )
    assert "It is noon." in res.stdout
    system_prompt = seen[0]
    assert '"name":"read_file"' in system_prompt
    assert '"name":"run_command"' not in system_prompt  # not offered to voice requests


def test_listen_allow_actions_offers_shell(env: Path, monkeypatch) -> None:
    seen: list[str] = []
    fake_model(monkeypatch, seen, [{"answer": "ok"}])
    monkeypatch.setattr(
        cli,
        "MicSource",
        lambda device=None: FakeMic([WAKE, noise(500), tone(900), noise(1500)]),
    )
    monkeypatch.setattr(cli, "OpenWakeWordDetector", FakeDetector)
    monkeypatch.setattr(
        cli,
        "WhisperTranscriber",
        lambda m, **kw: type("T", (), {"transcribe": lambda s, p: "hi"})(),
    )
    runner.invoke(app, ["voice", "listen", "--once", "--allow-actions"])
    assert '"name":"run_command"' in seen[0]


def test_listen_muted_hears_nothing(env: Path, monkeypatch) -> None:
    runner.invoke(app, ["voice", "mute"])
    called: list[int] = []
    monkeypatch.setattr(
        cli, "MicSource", lambda device=None: FakeMic([WAKE, tone(900), noise(1500)])
    )
    monkeypatch.setattr(cli, "OpenWakeWordDetector", FakeDetector)
    monkeypatch.setattr(
        cli,
        "WhisperTranscriber",
        lambda m, **kw: type(
            "T", (), {"transcribe": lambda s, p: called.append(1) or "x"}
        )(),
    )
    res = runner.invoke(app, ["voice", "listen", "--once"])
    assert res.exit_code == 0 and called == []


def test_listen_reports_missing_microphone(env: Path, monkeypatch) -> None:
    class Broken:
        def __enter__(self):
            raise AudioError("Could not open the microphone: nope")

        def __exit__(self, *a) -> None:
            pass

    monkeypatch.setattr(cli, "MicSource", Broken)
    monkeypatch.setattr(cli, "OpenWakeWordDetector", FakeDetector)
    res = runner.invoke(app, ["voice", "listen"])
    assert res.exit_code == 1 and "microphone" in res.stdout


def test_status_shows_a_custom_wake_model(env: Path, monkeypatch) -> None:
    model = env / "dumbledore.onnx"
    model.write_bytes(b"x")
    monkeypatch.setenv("DUMBLEDORE_WAKE_MODEL", str(model))
    assert "custom model" in runner.invoke(app, ["voice", "status"]).stdout


def test_bad_custom_model_is_reported(env: Path, monkeypatch) -> None:
    monkeypatch.setenv("DUMBLEDORE_WAKE_MODEL", str(env / "missing.onnx"))
    monkeypatch.setattr(cli, "MicSource", lambda device=None: FakeMic([]))
    for cmd in (["voice", "listen"], ["voice", "test-wake"]):
        res = runner.invoke(app, cmd)
        assert res.exit_code == 1 and "No wake word model" in res.stdout


def test_test_wake_prints_scores_and_a_summary(env: Path, monkeypatch) -> None:
    class Scorer(FakeDetector):
        word = "dumbledore"
        last_score = 0.0

        def process(self, frame: bytes) -> bool:
            fired = frame == WAKE
            self.last_score = (
                0.9 if fired else (0.2 if frame[:2] == b"\x01\x00" else 0.0)
            )
            return fired

    quiet = b"\x00" * FRAME_BYTES
    mid = b"\x01\x00" * (FRAME_BYTES // 2)
    monkeypatch.setattr(
        cli, "MicSource", lambda device=None: FakeMic([quiet, mid, WAKE, quiet])
    )
    monkeypatch.setattr(cli, "OpenWakeWordDetector", lambda *a, **k: Scorer())
    res = runner.invoke(app, ["voice", "test-wake", "--seconds", "3"])
    assert res.exit_code == 0
    assert "score 0.20" in res.stdout and "would wake" in res.stdout
    assert "Highest score 0.90, woke 1 time(s)" in res.stdout


def test_model_warming_is_rate_limited_and_can_be_switched_off(monkeypatch) -> None:
    import threading

    from dumbledore import cli
    from dumbledore.config import Settings

    started: list[object] = []

    class FakeThread:
        def __init__(self, target, daemon=None) -> None:
            self.target = target

        def start(self) -> None:
            started.append(self.target)

    monkeypatch.setattr(threading, "Thread", FakeThread)
    cli._WARMING["last"] = None
    cli._warm_model_in_background(Settings(keep_model_loaded_minutes=0))
    cli._warm_model_in_background(Settings(backend="openai"))
    assert started == []
    cli._warm_model_in_background(Settings())
    cli._warm_model_in_background(Settings())  # too soon after the first
    assert len(started) == 1
