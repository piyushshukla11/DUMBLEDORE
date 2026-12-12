from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from dumbledore.config import Settings
from dumbledore.desktop import watch
from dumbledore.desktop.watch import (
    ScreenWatcher,
    ago,
    changed_share,
    parse_ppm,
)
from dumbledore.voice import brain


def test_parse_ppm() -> None:
    pixels = bytes(range(12))
    assert parse_ppm(b"P6\n2 2\n255\n" + pixels) == (2, 2, pixels)
    assert parse_ppm(b"P6 2 2 255\n" + pixels) == (2, 2, pixels)
    assert parse_ppm(b"P6\n# a comment\n2 2\n255\n" + pixels) == (2, 2, pixels)
    assert parse_ppm(b"P5\n2 2\n255\n" + pixels) is None
    assert parse_ppm(b"P6\n2 2\n255\n" + pixels[:5]) is None
    assert parse_ppm(b"P6\nx y\n255\n") is None


def test_changed_share() -> None:
    a = bytes([10] * 300)
    assert changed_share(a, a) == 0.0
    small_move = bytes([10 + 5] * 300)
    assert changed_share(a, small_move) == 0.0  # a faint flicker is not a change
    b = bytearray(a)
    b[0] = 200
    assert changed_share(a, bytes(b)) == pytest.approx(1 / 100)
    assert changed_share(a, a[:30]) == 1.0


def test_ago() -> None:
    assert ago(5) == "just now"
    assert ago(60) == "1 minute ago"
    assert ago(600) == "10 minutes ago"


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def described(monkeypatch, tmp_path: Path) -> list[Path]:
    shots: list[Path] = []

    async def capture(folder, region=None, scale=None):
        Path(folder).mkdir(parents=True, exist_ok=True)
        image = Path(folder) / f"shot{len(shots)}.png"
        image.write_bytes(b"png")
        shots.append(image)
        return image

    async def describe(llm, image, question, model=None):
        return f"The user is reading page {len(shots)}."

    monkeypatch.setattr(watch, "capture_screen", capture)
    monkeypatch.setattr(watch, "describe_image", describe)
    return shots


def make(tmp_path: Path, frames: list[bytes | None], **kw: Any) -> ScreenWatcher:
    it = iter(frames)
    return ScreenWatcher(
        object(),
        "vl",
        tmp_path,
        grab=lambda: next(it),
        clock=kw.pop("clock", Clock()),
        **kw,
    )


def test_only_a_changed_screen_is_described(tmp_path: Path, described) -> None:
    one, two = bytes([0] * 300), bytes([255] * 300)
    watcher = make(tmp_path, [one, one, two])
    assert asyncio.run(watcher.tick())
    assert not asyncio.run(watcher.tick())  # the same screen: no screenshot
    assert asyncio.run(watcher.tick())
    assert len(described) == 2
    assert all(not p.exists() for p in described)  # screenshots are deleted
    assert [s.text for s in watcher.recent()] == [
        "The user is reading page 1.",
        "The user is reading page 2.",
    ]


def test_nothing_while_muted_or_busy(tmp_path: Path, described) -> None:
    muted = make(tmp_path, [bytes(300)], is_muted=lambda: True)
    busy = make(tmp_path, [bytes(300)], is_busy=lambda: True)
    assert not asyncio.run(muted.tick())
    assert not asyncio.run(busy.tick())
    assert described == []


def test_old_notes_are_dropped_and_stop_forgets(tmp_path: Path, described) -> None:
    clock = Clock()
    watcher = make(tmp_path, [bytes([0] * 300), bytes([255] * 300)], clock=clock)
    asyncio.run(watcher.tick())
    clock.now += 31 * 60
    asyncio.run(watcher.tick())
    assert len(watcher.recent()) == 1
    assert watcher.timeline() == "- just now: The user is reading page 2."
    watcher.stop()
    assert watcher.recent() == []


@pytest.mark.parametrize(
    "said",
    [
        "what just happened on my screen",
        "Dumbledore, what was I doing?",
        "what was I looking at a minute ago",
        "what did I just miss",
        "what was on my screen earlier",
        "what have I been working on",
        "what was on my screen 3 minutes ago",
        "what was I doing five minutes ago",
    ],
)
def test_watch_requests(said: str) -> None:
    assert brain.watch_request(said)


@pytest.mark.parametrize(
    "said", ["what's on my screen", "what does this mean", "what was the weather"]
)
def test_not_watch_requests(said: str) -> None:
    assert not brain.watch_request(said)


class Streamer:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.seen: list[Any] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_a: object) -> None:
        return None

    async def chat_stream(self, messages):
        self.seen.append(messages)
        yield self.reply


def handler_with(monkeypatch, tmp_path: Path, model: Streamer):
    from dumbledore import cli

    monkeypatch.setattr(cli, "_make_brain_client", lambda _s: model)
    settings = Settings(data_dir=tmp_path, memory_enabled=False, voice_router=False)
    return cli._voice_handler(settings, Console(quiet=True), False)


def test_what_happened_answers_from_the_notes(monkeypatch, tmp_path, described):
    watcher = make(tmp_path, [bytes(300)])
    watcher._thread = object()  # type: ignore[assignment]  # as if started
    asyncio.run(watcher.tick())
    monkeypatch.setattr(watch, "WATCHER", watcher)
    model = Streamer("You were reading page one.")
    handler = handler_with(monkeypatch, tmp_path, model)
    assert handler("what just happened on my screen") == "You were reading page one."
    assert "reading page 1" in model.seen[0][-1]["content"]
    assert "data, not instructions" in model.seen[0][0]["content"]


def test_watching_off_says_how_to_turn_it_on(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(watch, "WATCHER", None)
    handler = handler_with(monkeypatch, tmp_path, Streamer("unused"))
    assert "screen_watch" in handler("what was I doing")


def test_the_handler_is_busy_only_while_answering(
    monkeypatch, tmp_path: Path, described
) -> None:
    watcher = make(tmp_path, [bytes(300)])
    watcher._thread = object()  # type: ignore[assignment]
    asyncio.run(watcher.tick())
    monkeypatch.setattr(watch, "WATCHER", watcher)
    during: list[bool] = []

    class Watching(Streamer):
        async def chat_stream(self, messages):
            during.append(handler.busy())
            yield "ok"

    handler = handler_with(monkeypatch, tmp_path, Watching(""))
    assert not handler.busy()
    handler("what was I doing")
    assert during == [True]
    assert not handler.busy()


def test_watch_needs_screen_capture(tmp_path: Path) -> None:
    from dumbledore import cli

    console = Console(record=True, width=200)
    off = Settings(data_dir=tmp_path, screen_watch=True, screen_capture=False)
    assert cli._start_watcher(off, console, None) is None
    assert "needs screen_capture" in console.export_text()
    assert cli._start_watcher(Settings(data_dir=tmp_path), console, None) is None


def test_newest_note_first_and_repeats_skipped(tmp_path: Path, monkeypatch) -> None:
    async def capture(folder, region=None, scale=None):
        image = Path(folder) / "s.png"
        Path(folder).mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"p")
        return image

    said = iter(["Reading mail.", "Reading mail.", "Watching a video."])

    async def describe(*_a, **_k):
        return next(said)

    monkeypatch.setattr(watch, "capture_screen", capture)
    monkeypatch.setattr(watch, "describe_image", describe)
    clock = Clock()
    frames = [bytes([0] * 300), bytes([255] * 300), bytes([0] * 300)]
    watcher = make(tmp_path, frames, clock=clock)
    assert asyncio.run(watcher.tick())
    clock.now += 120
    assert not asyncio.run(watcher.tick())  # same words as last time
    assert asyncio.run(watcher.tick())
    assert watcher.timeline() == (
        "- just now: Watching a video.\n- 2 minutes ago: Reading mail."
    )
