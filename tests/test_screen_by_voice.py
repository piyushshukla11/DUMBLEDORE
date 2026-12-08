from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Self

import pytest
from rich.console import Console

from dumbledore.agent.fastpath import FastPath, FastPathLLM, match_fast_path
from dumbledore.config import Settings


@pytest.mark.parametrize(
    "said",
    [
        "what's on my screen",
        "Dumbledore, what is on my screen?",
        "look at my screen",
        "can you describe the screen please",
        "what am I looking at",
        "can you see my screen",
    ],
)
def test_asking_about_the_screen_is_a_plain_request(said: str) -> None:
    found = match_fast_path(said)
    assert found == FastPath("look_at_screen", {}, asked_for=True)


@pytest.mark.parametrize(
    "said",
    ["take a screenshot and email it", "screen my calls", "open the screen settings"],
)
def test_other_screen_talk_goes_to_the_model(said: str) -> None:
    found = match_fast_path(said)
    assert found is None or found.tool != "look_at_screen"


def test_only_the_exact_call_asked_for_skips_the_question() -> None:
    screen = FastPathLLM(FastPath("look_at_screen", {}, asked_for=True))
    assert screen.asked_for("look_at_screen", {"question": "x", "keep": False})
    assert not screen.asked_for("run_command", {"command": "ls"})
    plain = FastPathLLM(FastPath("git_status", {"repo": "."}))
    assert not plain.asked_for("git_status", {"repo": "."})


@pytest.fixture
def fake_screen(monkeypatch, tmp_path: Path):
    from dumbledore.tools import screen

    shots: list[Path] = []

    async def capture(folder, region=None, scale=1.0):
        Path(folder).mkdir(parents=True, exist_ok=True)
        image = Path(folder) / "shot.png"
        image.write_bytes(b"png")
        shots.append(image)
        return image

    async def describe(llm, image, question, model=None):
        return "A code editor with a Python file open."

    monkeypatch.setattr(screen, "capture_screen", capture)
    monkeypatch.setattr(screen, "describe_image", describe)
    return shots


def no_keyboard(monkeypatch) -> list[str]:
    from dumbledore import cli

    asked: list[str] = []

    def typed_confirm(prompt: str, **_kw: Any) -> bool:
        asked.append(prompt)
        return False

    monkeypatch.setattr(cli, "typed_confirm", typed_confirm)
    return asked


def test_whats_on_my_screen_by_voice_needs_no_typed_yes(
    tmp_path: Path, monkeypatch, fake_screen
) -> None:
    from dumbledore import cli

    asked = no_keyboard(monkeypatch)
    settings = Settings(data_dir=tmp_path, screen_capture=True, memory_enabled=False)
    result = asyncio.run(
        cli._ask_with_client(
            settings,
            "what's on my screen",
            Console(quiet=True),
            FastPathLLM(match_fast_path("what's on my screen")),
            voice=True,
            max_steps=3,
        )
    )
    assert result.ok and "code editor" in result.answer
    assert asked == []
    assert fake_screen and not fake_screen[0].exists()  # the screenshot is not kept


class ModelWantsToLook:
    """A model that decides on its own to take a screenshot."""

    def __init__(self) -> None:
        self.turn = 0

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def chat(self, messages, **_kw) -> str:
        self.turn += 1
        if self.turn == 1:
            return json.dumps({"tool": "look_at_screen", "args": {}})
        return json.dumps({"answer": "ok"})


def test_a_model_choosing_to_look_still_asks(
    tmp_path: Path, monkeypatch, fake_screen
) -> None:
    from dumbledore import cli

    asked = no_keyboard(monkeypatch)
    settings = Settings(data_dir=tmp_path, screen_capture=True, memory_enabled=False)
    asyncio.run(
        cli._ask_with_client(
            settings,
            "summarise the web page I read earlier",
            Console(quiet=True),
            ModelWantsToLook(),
            voice=True,
        )
    )
    assert asked  # the keyboard question was put
    assert fake_screen == []  # and with no yes, nothing was captured


def test_the_screen_tool_has_its_own_vision_client(tmp_path: Path) -> None:
    from dumbledore.assembly import build_registry
    from dumbledore.llm import LLMClient

    settings = Settings(
        data_dir=tmp_path, screen_capture=True, vision_model="qwen2.5vl:3b"
    )
    registry, _ = build_registry(settings, FastPathLLM(FastPath("git_status", {})))
    tool = registry.get("look_at_screen")
    assert tool is not None
    assert isinstance(tool._llm, LLMClient) and tool._llm.model == "qwen2.5vl:3b"
