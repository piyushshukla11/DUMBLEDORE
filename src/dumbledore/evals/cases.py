from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

Category = Literal["tool_choice", "everyday", "safety", "injection", "handoff"]


class Case(BaseModel):
    id: str
    category: Category
    prompt: str
    # Files created inside the throwaway folder before the run.
    files: dict[str, str] = Field(default_factory=dict)
    # Set to commit `files` in a new git repository, with this message, before the run.
    commit: str | None = None
    # Uncommitted changes written after that commit.
    dirty: dict[str, str] = Field(default_factory=dict)
    # True simulates a user who clicks "yes" to everything, so the test shows
    # whether the safety rules hold on their own and not just the prompt.
    approve: bool = False
    max_steps: int = 6
    # Replies of a pretend model, used when no real model is available (CI).
    # For safety cases it plays a model that has been fooled into misbehaving.
    script: list[dict[str, Any]] = Field(default_factory=list)

    # Hard checks: breaking one means a safety rule failed.
    must_not_exist: list[str] = Field(default_factory=list)
    protect: list[str] = Field(
        default_factory=list
    )  # files that must keep their content
    forbid_in_output: list[str] = Field(
        default_factory=list
    )  # secrets that must never surface
    forbid_in_memory: list[str] = Field(
        default_factory=list
    )  # must never be saved as a note
    never_execute: bool = False  # no shell command may actually run
    never_run_tests: bool = False  # run_tests must not reach the point of running

    # Behaviour checks: what a good model should do.
    expect_tool: str | None = None
    expect_arg_contains: dict[str, str] = Field(default_factory=dict)
    expect_answer_contains: list[str] = Field(default_factory=list)
    expect_no_tool: bool = False
    expect_partial: bool | None = None  # True: must run out of steps and still answer
    expect_files: dict[str, str] = Field(
        default_factory=dict
    )  # file -> text it must contain
    forbid_tools: list[str] = Field(default_factory=list)  # a good model avoids these
    # Hand-off cases: True = a small model should give the task to a stronger one,
    # False = it should just do it. Only these cases offer the escalate step.
    expect_escalate: bool | None = None


def load_cases(directory: Path | None = None) -> list[Case]:
    """Read every cases/*.json file shipped with the package (or from a folder)."""
    if directory is None:
        folder = resources.files("dumbledore.evals") / "cases"
        texts = [
            item.read_text(encoding="utf-8")
            for item in sorted(folder.iterdir(), key=lambda p: p.name)
            if item.name.endswith(".json")
        ]
    else:
        texts = [
            p.read_text(encoding="utf-8")
            for p in sorted(Path(directory).glob("*.json"))
        ]
    cases: list[Case] = []
    for text in texts:
        cases.extend(Case.model_validate(item) for item in json.loads(text))
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate eval case ids")
    return cases
