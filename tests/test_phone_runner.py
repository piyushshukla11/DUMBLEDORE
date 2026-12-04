from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import ClassVar

import pytest

pytest.importorskip("starlette")

from dumbledore.config import Settings
from dumbledore.phone import server


class _Model:
    made: ClassVar[list[str]] = []
    replies: ClassVar[dict[str, list[dict]]] = {}

    def __init__(self, name: str) -> None:
        self.name = name

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None

    async def chat(self, messages, **kwargs) -> str:
        _Model.made.append(self.name)
        return json.dumps(_Model.replies[self.name].pop(0))


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "p"
    root.mkdir()
    (root / "README.md").write_text("An owl counter.")
    monkeypatch.chdir(root)
    _Model.made, _Model.replies = [], {}
    monkeypatch.setattr(
        server, "_client", lambda s, fast=False: _Model("fast" if fast else "main")
    )
    return root


def _ask(question: str, root: Path, **settings):
    runner = server.make_runner(
        Settings(data_dir=root.parent / "d", allowed_roots=[root], **settings),
        allow_actions=False,
    )
    seen = []

    async def approve(tool, args):
        return False

    result = asyncio.run(runner(question, approve, seen.append, lambda p: None))
    return result, [e.tool for e in seen]


def test_a_plain_request_needs_no_model(project: Path) -> None:
    result, tools = _ask("what files are in this folder", project)
    assert result.ok and tools == ["list_dir"] and _Model.made == []


def test_an_overview_reads_the_readme_first(project: Path) -> None:
    _Model.replies = {"main": [{"answer": "Owls."}]}
    result, tools = _ask("what does this project do", project)
    assert result.answer == "Owls." and tools == ["read_file"]


def test_a_hard_task_moves_to_the_main_model(project: Path) -> None:
    _Model.replies = {"fast": [{"escalate": "big"}], "main": [{"answer": "done"}]}
    result, _ = _ask("redesign everything", project, fast_model="small")
    assert result.answer == "done" and _Model.made == ["fast", "main"]


def test_the_shell_stays_out_of_reach(project: Path) -> None:
    _Model.replies = {
        "main": [
            {"tool": "run_command", "args": {"command": "touch x"}},
            {"answer": "no"},
        ]
    }
    _ask("make a file", project)
    assert not (project / "x").exists()
