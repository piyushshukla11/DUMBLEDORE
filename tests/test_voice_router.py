from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Self

import pytest
from rich.console import Console

from dumbledore.agent.fastpath import FastPath, match_fast_path
from dumbledore.agent.smalltalk import math_answer, spoken_number
from dumbledore.config import Settings
from dumbledore.voice import brain


@pytest.mark.parametrize(
    ("said", "history", "job"),
    [
        ("what is the capital of japan", False, brain.QUESTION),
        ("explain gravity", False, brain.QUESTION),
        ("write a short poem about the sea", False, brain.QUESTION),
        ("translate thank you to french", False, brain.QUESTION),
        ("and what is its population", True, brain.QUESTION),
        ("where is the file you just made", True, brain.QUESTION),
        ("make a text file called shopping list", False, brain.TASK),
        ("write a note saying buy milk", False, brain.TASK),
        ("how many files are in my downloads", False, brain.TASK),
        ("what's the git status of my dumbledore project", False, brain.TASK),
        ("add one more line to it", True, brain.TASK),
        ("a wide bend", False, brain.AGENT),
        ("dumbbell door", False, brain.AGENT),
        ("hello", False, brain.AGENT),
    ],
)
def test_route(said: str, history: bool, job: str) -> None:
    assert brain.route(said, history) == job


class Picks:
    """A model that writes one fixed reply and records what it was sent."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.sent: list[Any] = []

    async def chat(self, messages, response_schema=None, **_kw) -> str:
        self.sent.append((messages, response_schema))
        return self.reply


def registry(tmp_path: Path):
    from dumbledore.assembly import build_registry

    settings = Settings(data_dir=tmp_path / "data", allowed_roots=[tmp_path])
    return build_registry(settings, None, restricted=True)[0]


def test_a_task_is_exactly_one_valid_tool_call(tmp_path: Path) -> None:
    model = Picks(
        json.dumps({"tool": "write_file", "args": {"path": "/d/a.txt", "content": "x"}})
    )
    picked = asyncio.run(brain.pick_tool(model, "make a file", registry(tmp_path)))
    assert picked == FastPath(
        "write_file", {"path": "/d/a.txt", "content": "x", "overwrite": False}
    )
    _messages, schema = model.sent[0]
    variants = schema["anyOf"]
    assert not any("answer" in v.get("properties", {}) for v in variants)  # no talking
    assert any("ask" in v.get("properties", {}) for v in variants)
    names = {
        v["properties"]["tool"]["const"] for v in variants if "tool" in v["properties"]
    }
    assert names <= set(brain.TASK_TOOLS) and "run_command" not in names


def test_nonsense_gets_a_question_back(tmp_path: Path) -> None:
    model = Picks(json.dumps({"ask": "What should I make six times?"}))
    picked = asyncio.run(brain.pick_tool(model, "make it 6 times", registry(tmp_path)))
    assert picked == "What should I make six times?"


@pytest.mark.parametrize(
    "reply",
    [
        "not json",
        json.dumps({"tool": "run_command", "args": {"command": "ls"}}),
        json.dumps({"tool": "write_file", "args": {}}),
    ],
)
def test_a_bad_pick_hands_over(tmp_path: Path, reply: str) -> None:
    assert (
        asyncio.run(brain.pick_tool(Picks(reply), "do it", registry(tmp_path))) is None
    )


def test_repairs(tmp_path: Path) -> None:
    project = tmp_path / "Projects" / "dumbledore"
    project.mkdir(parents=True)
    fixed = brain.repair(FastPath("git_status", {"repo": "dumbledore"}), home=tmp_path)
    assert fixed == FastPath("git_status", {"repo": str(project)})
    apps, sites = {"spotify", "brave"}, {"youtube", "github"}
    assert brain.repair(
        FastPath("open_site", {"site": "spotify"}), apps, sites
    ) == FastPath("open_app", {"name": "spotify"})
    assert brain.repair(
        FastPath("open_app", {"name": "github"}), apps, sites
    ) == FastPath("open_site", {"site": "github"})
    asked = brain.repair(FastPath("open_site", {"site": "room"}), apps, sites)
    assert isinstance(asked, str) and "room" in asked


class Streams:
    def __init__(self, *pieces: str) -> None:
        self.pieces = pieces
        self.sent: list[Any] = []

    async def chat_stream(self, messages, **_kw):
        self.sent.append(messages)
        for piece in self.pieces:
            yield piece


def test_a_question_gets_no_tools_and_streams() -> None:
    model = Streams("Tokyo ", "is the capital.")
    heard: list[str] = []
    said = asyncio.run(brain.answer(model, "capital of japan", (), heard.append))
    assert said == "Tokyo is the capital." and heard == ["Tokyo ", "is the capital."]
    system = model.sent[0][0]["content"]
    assert "never say you are doing" in system and "tool" not in system.lower()


@pytest.mark.parametrize(
    ("said", "expected"),
    [
        ("what is two hundred times fifteen", "two hundred times fifteen is 3,000."),
        ("what's 12 plus 30?", "12 plus 30 is 42."),
        ("calculate 100 divided by 8", "100 divided by 8 is 12.5."),
        ("Dumbledore, what is 7 x 6", "7 x 6 is 42."),
        ("what is one thousand two hundred and five minus five", None),
        ("what is ten divided by zero", "You can't divide by zero."),
    ],
)
def test_spoken_arithmetic(said: str, expected: str | None) -> None:
    if expected is None:
        assert math_answer(said).endswith("is 1,200.")
    else:
        assert math_answer(said) == expected


@pytest.mark.parametrize(
    "said", ["what is the capital of france", "what is 5 times the speed of light"]
)
def test_not_arithmetic(said: str) -> None:
    assert math_answer(said) is None


def test_spoken_numbers() -> None:
    assert spoken_number(["two", "hundred", "and", "fifteen"]) == 215
    assert spoken_number(["three", "thousand"]) == 3000
    assert spoken_number(["1,000"]) == 1000
    assert spoken_number(["banana"]) is None


@pytest.mark.parametrize(
    "said", ["what do you remember about me", "what do you know about me"]
)
def test_what_it_remembers_is_read_not_written(said: str) -> None:
    assert match_fast_path(said) == FastPath("recall", {"query": "me"})


def test_programs_by_their_first_word_and_with_browser_after() -> None:
    from dumbledore.tools.apps import App, find_app, spoken_names

    apps = {
        "brave-origin": App(
            "brave-origin", "Brave Origin", Path("/x/brave.desktop"), False, False
        ),
        "org.gnome.Nautilus": App(
            "org.gnome.Nautilus", "Files", Path("/x/files.desktop"), False, False
        ),
    }
    names = spoken_names(apps)
    assert "brave" in names and find_app("brave", apps).name == "Brave Origin"
    assert match_fast_path("open the brave browser", apps=names) == FastPath(
        "open_app", {"name": "brave"}
    )


class Null:
    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None


def _handler(tmp_path: Path, monkeypatch, client: Any, yes: bool = True):
    from dumbledore import cli

    agent: list[str] = []

    async def fake_agent(settings, question, console, model, **kw):
        from dumbledore.agent.fastpath import FastPathLLM
        from dumbledore.agent.loop import AgentResult

        if isinstance(model, FastPathLLM):  # the one picked step goes through the loop
            return await real(settings, question, console, model, **kw)
        agent.append(question)
        return AgentResult(ok=True, answer="from the agent")

    real = cli._ask_with_client
    monkeypatch.setattr(cli, "_ask_with_client", fake_agent)
    monkeypatch.setattr(cli, "_make_client", lambda settings: client)
    settings = Settings(
        data_dir=tmp_path / "data", allowed_roots=[tmp_path], memory_enabled=False
    )
    handler = cli._voice_handler(settings, Console(quiet=True), False, [lambda q: yes])
    return handler, agent


class Both(Null, Streams):
    def __init__(self, reply: str, *pieces: str) -> None:
        Streams.__init__(self, *pieces)
        self.reply = reply
        self.model = "m"
        self.max_tokens = 400

    async def chat(self, messages, **_kw) -> str:
        return self.reply


def test_a_question_never_reaches_the_agent(tmp_path: Path, monkeypatch) -> None:
    handler, agent = _handler(
        tmp_path, monkeypatch, Both("", "Jupiter is the largest.")
    )
    assert handler("what is the largest planet") == "Jupiter is the largest."
    assert agent == []


def test_a_task_is_done_in_one_step(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "list.txt"
    step = json.dumps(
        {"tool": "write_file", "args": {"path": str(target), "content": "milk"}}
    )
    handler, agent = _handler(tmp_path, monkeypatch, Both(step))
    reply = handler("make a text file called list with milk")
    assert target.read_text() == "milk" and agent == []
    assert str(target) in reply


def test_saying_no_leaves_it_and_says_nothing_more(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "list.txt"
    step = json.dumps(
        {"tool": "write_file", "args": {"path": str(target), "content": "milk"}}
    )
    handler, agent = _handler(tmp_path, monkeypatch, Both(step), yes=False)
    assert handler("make a text file called list with milk") == ""
    assert not target.exists() and agent == []


def test_a_failed_step_goes_to_the_agent(tmp_path: Path, monkeypatch) -> None:
    step = json.dumps(
        {"tool": "read_file", "args": {"path": str(tmp_path / "missing.txt")}}
    )
    handler, agent = _handler(tmp_path, monkeypatch, Both(step))
    assert handler("show me what is written in the missing file") == "from the agent"
    assert len(agent) == 1


def test_the_router_can_be_turned_off(tmp_path: Path, monkeypatch) -> None:
    from dumbledore import cli

    _handler(tmp_path, monkeypatch, Both("", "x"))  # the agent is faked from here on
    settings = Settings(
        data_dir=tmp_path / "d", voice_router=False, memory_enabled=False
    )
    off = cli._voice_handler(settings, Console(quiet=True), False)
    assert off("what is the largest planet") == "from the agent"
