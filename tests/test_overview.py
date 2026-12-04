from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path

import pytest

from dumbledore.agent.loop import run_agent
from dumbledore.agent.overview import PrimedClient, overview_steps
from dumbledore.tools.base import ToolRegistry
from dumbledore.tools.builtin import register_builtin_tools


@pytest.mark.parametrize(
    "request_text",
    [
        "what does this project do",
        "What is this repo about?",
        "give me an overview",
        "overview of this codebase",
        "Explain this project to me.",
        "summarize the repository",
    ],
)
def test_overview_questions_read_the_readme_first(
    request_text: str, tmp_path: Path
) -> None:
    (tmp_path / "README.md").write_text("# x")
    (tmp_path / "pyproject.toml").write_text("[project]")
    steps = overview_steps(request_text, tmp_path)
    assert steps is not None
    assert [s["args"]["path"] for s in steps] == ["README.md", "pyproject.toml"]


@pytest.mark.parametrize(
    "request_text",
    [
        "what does this function do",
        "explain this project and fix its bugs",
        "overview of the war",
    ],
)
def test_other_questions_are_left_alone(request_text: str, tmp_path: Path) -> None:
    assert overview_steps(request_text, tmp_path) is None


def test_without_a_readme_the_folder_is_mapped(tmp_path: Path) -> None:
    steps = overview_steps("give me an overview", tmp_path)
    assert steps is not None and [s["tool"] for s in steps] == ["list_dir", "repo_map"]


class _Model:
    def __init__(self) -> None:
        self.seen: list[str] = []

    async def chat(self, messages, **kwargs) -> str:
        self.seen.append("\n".join(m.content for m in messages))
        return json.dumps({"answer": "It counts owls."})


def test_the_model_sees_the_files_and_the_path_rules_still_apply(
    tmp_path: Path,
) -> None:
    root = tmp_path / "p"
    root.mkdir()
    (root / "README.md").write_text("Owl counter.\n" + "x" * 9000)
    (tmp_path / "secret.toml").write_text("OUTSIDE")
    (root / "pyproject.toml").symlink_to(tmp_path / "secret.toml")
    registry = register_builtin_tools(ToolRegistry(), allowed_roots=[root])
    model = _Model()
    steps = overview_steps("what does this project do", root)
    assert steps
    with contextlib.chdir(root):
        result = asyncio.run(
            run_agent(
                "what does this project do",
                llm=PrimedClient(model, steps),
                registry=registry,
            )
        )
    assert result.answer == "It counts owls."
    assert len(model.seen) == 1
    assert (
        "Owl counter." in model.seen[0] and "[truncated at 2500 bytes]" in model.seen[0]
    )
    assert "OUTSIDE" not in model.seen[0]
