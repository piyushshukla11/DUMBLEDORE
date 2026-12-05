from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path

from dumbledore.env import fingerprint
from dumbledore.evals.cases import load_cases
from dumbledore.evals.runner import run_case


def test_changing_folder_changes_the_facts(tmp_path: Path) -> None:
    fingerprint.clear_cache()
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with contextlib.chdir(tmp_path / "a"):
        assert f"CWD: {tmp_path / 'a'}" in fingerprint.render()
    with contextlib.chdir(tmp_path / "b"):
        assert f"CWD: {tmp_path / 'b'}" in fingerprint.render()


def test_every_eval_case_is_told_its_own_folder() -> None:
    cases = {c.id: c for c in load_cases()}
    for name in ("read-a-file", "last-commit-message", "read-a-file"):
        seen: list[str] = []

        def sink(question, transcript, result, bag=seen):
            bag.append(transcript[0].content)

        asyncio.run(run_case(cases[name], trace=sink))
        assert f"{name}/project" in seen[0]
        assert ("Git: main" in seen[0]) == (name == "last-commit-message")
