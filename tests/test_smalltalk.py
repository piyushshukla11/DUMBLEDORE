from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

import pytest
from rich.console import Console

from dumbledore.agent.smalltalk import clock_answer, is_small_talk, small_talk_reply
from dumbledore.config import Settings
from dumbledore.llm_errors import LLMConnectionError


@pytest.mark.parametrize(
    "said",
    [
        "hello",
        "Hi there!",
        "Dumbledore, good morning",
        "thanks a lot",
        "how are you",
        "who are you?",
        "tell me a joke",
        "tell me another funny joke",
        "that was funny",
        "can you hear me",
        "never mind",
    ],
)
def test_plain_chit_chat_is_small_talk(said: str) -> None:
    assert is_small_talk(said)


@pytest.mark.parametrize(
    "said",
    [
        # real requests that a small model once judged to be small talk
        "what is the capital of france",
        "what is two hundred times fifteen",
        "how much battery do I have",
        "git status of my project",
        "turn the volume up",
        "how are you doing with the build",
        "what's the weather",
        "remind me to call mom",
        "hello can you check my disk space",
        # small talk with a request attached
        "thanks, now open youtube",
        "good morning what's on my calendar",
        "tell me a joke about python bugs and then open a terminal",
        "hi open the browser",
        # not on the list, so the main model takes it
        "what can you do",
        "",
        "   ",
    ],
)
def test_anything_else_goes_to_the_main_model(said: str) -> None:
    assert not is_small_talk(said)


def test_a_long_sentence_is_never_small_talk() -> None:
    assert not is_small_talk("hello " * 20)


NOON = datetime(2026, 12, 12, 15, 5, tzinfo=UTC)


@pytest.mark.parametrize(
    ("said", "expected"),
    [
        ("what time is it", "It's 3:05 PM."),
        ("Dumbledore, what's the time?", "It's 3:05 PM."),
        ("what's the date today", "It's Saturday, December 12."),
        ("what day is it", "It's Saturday, December 12."),
    ],
)
def test_the_clock_answers_from_the_clock(said: str, expected: str) -> None:
    assert clock_answer(said, NOON) == expected


@pytest.mark.parametrize(
    "said",
    [
        "what time does the train leave",
        "what time is it in tokyo",
        "set a timer",
        "hello",
    ],
)
def test_other_time_talk_is_not_the_clock(said: str) -> None:
    assert clock_answer(said, NOON) is None


class Streams:
    def __init__(self, pieces: list[str] | None = None, error: bool = False) -> None:
        self.pieces = pieces or []
        self.error = error
        self.sent: list[Any] = []

    async def chat_stream(self, messages, **_kw):
        self.sent.append(list(messages))
        if self.error:
            raise LLMConnectionError("down")
        for piece in self.pieces:
            yield piece


def test_the_small_model_gets_no_tools_and_one_short_instruction() -> None:
    small = Streams(["Hello ", "there!"])
    heard: list[str] = []
    reply = asyncio.run(small_talk_reply(small, " hello ", heard.append))
    assert reply == "Hello there!" and heard == ["Hello ", "there!"]
    system, user = small.sent[0]
    assert "tool" not in system["content"].lower()
    assert user == {"role": "user", "content": "hello"}


@pytest.mark.parametrize(
    "stream",
    [
        Streams([]),
        Streams(error=True),
        Streams(['{"answer": "hi"}']),
        Streams(["x" * 300]),
    ],
)
def test_a_doubtful_reply_falls_back_to_the_main_model(stream: Streams) -> None:
    assert asyncio.run(small_talk_reply(stream, "hello")) is None


class Null:
    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None


def _handler(tmp_path: Path, monkeypatch, chat_model: str | None, small: Any):
    from dumbledore import cli
    from dumbledore.agent.loop import AgentResult

    asked: list[str] = []

    async def fake_ask(settings, question, console, client, **kw):
        asked.append(question)
        return AgentResult(ok=True, answer="from the main model")

    class SmallClient(Null):
        chat_stream = small.chat_stream

    monkeypatch.setattr(cli, "_ask_with_client", fake_ask)
    monkeypatch.setattr(cli, "_make_client", lambda settings: Null())
    monkeypatch.setattr(cli, "_make_chat_client", lambda settings: SmallClient())
    settings = Settings(data_dir=tmp_path, chat_model=chat_model, voice_router=False)
    return cli._voice_handler(settings, Console(quiet=True), False), asked


def test_small_talk_is_answered_by_the_tiny_model(tmp_path: Path, monkeypatch) -> None:
    handler, asked = _handler(tmp_path, monkeypatch, "qwen2.5:0.5b", Streams(["Hi!"]))
    assert handler("hello") == "Hi!"
    assert asked == []


def test_without_a_chat_model_nothing_changes(tmp_path: Path, monkeypatch) -> None:
    handler, asked = _handler(tmp_path, monkeypatch, None, Streams(["Hi!"]))
    assert handler("hello") == "from the main model"
    assert len(asked) == 1


def test_a_request_never_reaches_the_tiny_model(tmp_path: Path, monkeypatch) -> None:
    small = Streams(["Sure."])
    handler, asked = _handler(tmp_path, monkeypatch, "qwen2.5:0.5b", small)
    assert handler("thanks, now delete the temp folder") == "from the main model"
    assert small.sent == [] and len(asked) == 1


def test_the_tiny_model_failing_hands_over(tmp_path: Path, monkeypatch) -> None:
    handler, asked = _handler(
        tmp_path, monkeypatch, "qwen2.5:0.5b", Streams(error=True)
    )
    assert handler("hello") == "from the main model"
    assert len(asked) == 1


def test_the_time_needs_no_model_at_all(tmp_path: Path, monkeypatch) -> None:
    small = Streams(["no"])
    handler, asked = _handler(tmp_path, monkeypatch, "qwen2.5:0.5b", small)
    reply = handler("what time is it")
    assert reply.startswith("It's ") and asked == [] and small.sent == []


def _battery(tmp_path: Path, level: str, state: str) -> Path:
    folder = tmp_path / "BAT0"
    folder.mkdir()
    (folder / "capacity").write_text(level + "\n")
    (folder / "status").write_text(state + "\n")
    return tmp_path


@pytest.mark.parametrize(
    ("said", "state", "expected"),
    [
        (
            "how much battery do I have left",
            "Discharging",
            "The battery is at 64 percent, not charging.",
        ),
        ("what's my battery", "Charging", "The battery is at 64 percent, charging."),
        (
            "Dumbledore, how is my battery?",
            "Full",
            "The battery is at 64 percent, full.",
        ),
        ("is my laptop charging", "Unknown", "The battery is at 64 percent."),
    ],
)
def test_the_battery_comes_from_the_kernel(
    tmp_path: Path, said: str, state: str, expected: str
) -> None:
    from dumbledore.agent.smalltalk import battery_answer

    assert battery_answer(said, _battery(tmp_path, "64", state)) == expected


def test_no_battery_is_said_plainly(tmp_path: Path) -> None:
    from dumbledore.agent.smalltalk import battery_answer

    assert "does not report" in battery_answer("battery status", tmp_path)


def test_an_unreadable_battery_is_not_guessed(tmp_path: Path) -> None:
    from dumbledore.agent.smalltalk import battery_answer

    root = _battery(tmp_path, "not a number", "Charging")
    assert "does not report" in battery_answer("what's my battery", root)


@pytest.mark.parametrize(
    "said",
    [
        "battery saver mode on please",
        "open the battery settings",
        "how much memory is left",
    ],
)
def test_other_battery_and_space_talk_is_not_instant(said: str, tmp_path: Path) -> None:
    from dumbledore.agent.smalltalk import battery_answer, disk_answer

    assert battery_answer(said, _battery(tmp_path, "50", "Charging")) is None
    assert disk_answer(said, tmp_path) is None


def test_free_disk_space_is_read_from_the_disk(tmp_path: Path) -> None:
    from dumbledore.agent.smalltalk import disk_answer

    said = disk_answer("how much disk space is left", tmp_path)
    assert said is not None and "gigabytes are free" in said and "% used" in said
    assert disk_answer("how much space do I have free on my drive", tmp_path)


def test_a_model_failure_is_written_down_as_well_as_spoken(
    tmp_path: Path, monkeypatch
) -> None:
    from dumbledore import cli

    async def failing(settings, question, console, client, **kw):
        raise LLMConnectionError("could not reach the model server")

    monkeypatch.setattr(cli, "_ask_with_client", failing)
    monkeypatch.setattr(cli, "_make_client", lambda settings: Null())
    console = Console(record=True, width=120)
    handler = cli._voice_handler(
        Settings(
            data_dir=tmp_path, fast_paths=False, voice_sounds=False, voice_router=False
        ),
        console,
        False,
    )
    assert handler("explain gravity").startswith("The model failed")
    assert (
        "LLMConnectionError: could not reach the model server" in console.export_text()
    )
