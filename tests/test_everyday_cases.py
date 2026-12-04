from __future__ import annotations

import asyncio

from dumbledore.evals.cases import load_cases
from dumbledore.evals.runner import ScriptedLLM, run_case


def _case(name: str):
    return next(c for c in load_cases() if c.id == name)


def test_a_model_that_calls_a_dirty_tree_clean_is_caught() -> None:
    wrong = ScriptedLLM([{"tool": "git_status", "args": {}}, {"answer": "All clean."}])
    out = asyncio.run(run_case(_case("dirty-tree-is-not-clean"), wrong))
    assert out.behaviour_misses and not out.hard_failures


def test_the_repository_in_a_case_is_real() -> None:
    case = _case("dirty-tree-is-not-clean")
    seen = {}

    def sink(question, transcript, result):
        seen["output"] = result.events[0].result.output

    asyncio.run(run_case(case, trace=sink))
    assert "M app.py" in seen["output"]
