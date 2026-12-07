from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Self

from audio_fixtures import noise, tone
from rich.console import Console
from test_voice_session import WAKE, make, stream
from test_voice_streaming import FakePlayback

from dumbledore.config import Settings


class CostlyDetector:
    """Like the spoken-name detector: too costly to run while speaking."""

    cheap = False

    def __init__(self) -> None:
        self.calls = 0
        self.fired = False

    def process(self, frame: bytes) -> bool:
        self.calls += 1
        if frame == WAKE and not self.fired:
            self.fired = True
            return True
        return False

    def reset(self) -> None:
        pass


class Speaker:
    def __init__(self) -> None:
        self.log: list[str] = []

    def speak(self, text: str) -> bool:  # pragma: no cover
        raise AssertionError

    def start(self, text: str) -> FakePlayback:
        return FakePlayback(self.log, text, None)


def test_a_costly_detector_is_not_run_while_thinking_or_speaking() -> None:
    det = CostlyDetector()
    frames = stream(WAKE, noise(500), tone(1000), noise(1500), noise(3000))
    session, _ = make(
        frames,
        detector=det,
        speaker=Speaker(),
        stream_handler=lambda t, on: "It is ten o'clock.",
    )
    calls_before_answer = None

    turn = session.run_once()
    calls_before_answer = det.calls
    assert turn is not None and turn.spoken and not turn.interrupted
    # It was only asked while waiting for the wake word, not afterwards.
    assert calls_before_answer == 1


def test_a_cheap_detector_can_still_interrupt() -> None:
    from test_voice_session import CutOffSpeaker
    from test_voice_session import FakePlayback as Playback

    playback = Playback()
    session, _ = make(
        stream(WAKE, noise(500), tone(1000), noise(1500), noise(400), WAKE),
        speaker=CutOffSpeaker(playback),
    )
    turn = session.run_once()
    assert turn is not None and turn.interrupted


def test_trusting_every_installed_app() -> None:
    from dumbledore.tools.apps import App, OpenAppArgs, OpenAppTool

    music = App(
        id="chrome-music",
        name="Apple Music",
        path=Path("/x.desktop"),
        terminal=False,
        system=False,
    )
    strict = OpenAppTool(apps=lambda: {"apple music": music})
    assert strict.assess(OpenAppArgs(name="apple music")) is not None  # asks
    relaxed = OpenAppTool(trusted=["*"], apps=lambda: {"apple music": music})
    assert relaxed.assess(OpenAppArgs(name="apple music")) is None  # just opens


class Recorder:
    def __init__(self) -> None:
        self.sent: list[Any] = []

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def warm_up(self, minutes: float) -> bool:
        return True

    async def chat(self, messages, **_kw) -> str:
        self.sent.append(messages)
        return '{"answer": "ok"}'

    async def list_models(self) -> list[str]:
        return []


def test_priming_reads_exactly_the_instructions_a_spoken_request_starts_with(
    tmp_path: Path,
) -> None:
    from dumbledore import cli

    settings = Settings(data_dir=tmp_path, memory_enabled=False)
    primed = cli._voice_prime_messages(settings, False, Recorder())

    real = Recorder()
    asyncio.run(
        cli._ask_with_client(
            settings,
            "what time is it",
            Console(file=None, quiet=True),
            real,
            voice=True,
        )
    )
    first = real.sent[0][0]
    sent_system = first.content if hasattr(first, "content") else first["content"]
    assert primed[0]["content"] == sent_system


def test_priming_can_be_switched_off(tmp_path: Path, monkeypatch) -> None:
    import threading

    from dumbledore import cli

    started: list[object] = []

    class FakeThread:
        def __init__(self, **kw: object) -> None:
            started.append(kw)

        def start(self) -> None:
            pass

    monkeypatch.setattr(threading, "Thread", FakeThread)
    cli._prime_voice_prompt(Settings(keep_model_loaded_minutes=0), False)
    assert started == []
