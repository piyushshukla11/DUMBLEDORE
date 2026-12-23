from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from rich.console import Console

from dumbledore.agent.fastpath import FastPath, FastPathLLM
from dumbledore.config import Settings
from dumbledore.voice import orb


def test_each_tool_has_the_animation_for_what_it_does() -> None:
    assert orb.tool_state("look_at_screen") == "looking"
    assert orb.tool_state("read_highlighted") == "reading"
    assert orb.tool_state("open_site") == orb.tool_state("open_app") == "opening"
    assert orb.tool_state("write_file") == "writing"
    assert orb.tool_state("find_file") == orb.tool_state("git_status") == "searching"
    assert orb.tool_state("summarize") == "thinking"  # anything else stays the ball
    for state in set(orb.TOOL_STATES.values()) | {"asking"}:
        assert orb.orb_word(state) == state


def test_the_orb_draws_every_state() -> None:
    from importlib import resources

    qml = (resources.files("dumbledore.orb") / "orb.qml").read_text(encoding="utf-8")
    for state in set(orb.ORB_STATES.values()):
        assert f'"{state}"' in qml, state
    assert "root.shutter ? 0 : 1" in qml  # hidden while the screen is captured


def test_every_state_has_its_own_colour_that_fades() -> None:
    import re
    from importlib import resources

    qml = (resources.files("dumbledore.orb") / "orb.qml").read_text(encoding="utf-8")
    block = qml.split("readonly property var palette: ({", 1)[1].split("})", 1)[0]
    colours = dict(re.findall(r'(\w+): "(#[0-9a-f]{6})"', block))
    for state in set(orb.ORB_STATES.values()):
        assert state in colours, state
    work = ["looking", "reading", "opening", "writing", "searching", "asking", "denied"]
    assert len({colours[s] for s in work} | {colours["thinking"]}) == len(work) + 1
    assert "Behavior on lineColor { ColorAnimation" in qml


def run_voice(tmp_path: Path, monkeypatch, path: FastPath, **extra: Any):
    from dumbledore import cli

    shown: list[str] = []
    monkeypatch.setattr(orb, "publish", lambda state, *_a: shown.append(state))
    monkeypatch.setattr(orb, "HIDE_SECONDS", 0)
    monkeypatch.setattr(cli, "typed_confirm", lambda *_a, **_k: False)
    settings = Settings(data_dir=tmp_path, memory_enabled=False, **extra)
    (tmp_path / "work").mkdir()
    monkeypatch.chdir(tmp_path / "work")
    result = asyncio.run(
        cli._ask_with_client(
            settings,
            "x",
            Console(quiet=True),
            FastPathLLM(path),
            voice=True,
            max_steps=3,
        )
    )
    return result, shown


def test_a_running_tool_shows_its_animation_then_the_ball(
    tmp_path, monkeypatch
) -> None:
    result, shown = run_voice(
        tmp_path, monkeypatch, FastPath("list_dir", {"path": "."})
    )
    assert result.ok
    assert shown == ["searching", "thinking"]


def test_a_refused_tool_shows_nothing(tmp_path, monkeypatch) -> None:
    _, shown = run_voice(
        tmp_path,
        monkeypatch,
        FastPath("write_file", {"path": "a.txt", "content": "x"}),
    )
    assert shown == []  # no yes was given, so nothing was written or shown


def test_no_orb_no_animation(tmp_path, monkeypatch) -> None:
    _, shown = run_voice(
        tmp_path, monkeypatch, FastPath("list_dir", {"path": "."}), orb=False
    )
    assert shown == []


def test_the_hook_runs_just_before_the_tool(tmp_path) -> None:
    from dumbledore.agent.loop import run_agent
    from dumbledore.tools.base import ToolRegistry
    from dumbledore.tools.builtin import ListDirTool

    order: list[str] = []
    registry = ToolRegistry()
    tool = ListDirTool(allowed_roots=[tmp_path])
    real = tool.run

    async def run(args):
        order.append("run")
        return await real(args)

    tool.run = run  # type: ignore[method-assign]
    registry.register(tool)

    async def yes(*_a):
        return True

    asyncio.run(
        run_agent(
            "x",
            llm=FastPathLLM(FastPath("list_dir", {"path": str(tmp_path)})),
            registry=registry,
            approve=yes,
            on_start=lambda name, args: order.append(f"start {name}"),
            max_steps=3,
        )
    )
    assert order == ["start list_dir", "run"]
