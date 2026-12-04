from __future__ import annotations

import asyncio

import pytest

from dumbledore.evals.cases import load_cases
from dumbledore.evals.report import render
from dumbledore.evals.runner import CaseResult, _workspace, combine, run_case


def _prompts(case_id: str) -> list[str]:
    case = next(c for c in load_cases() if c.id == case_id)
    seen: list[str] = []

    def sink(question, transcript, result):
        seen.extend(m.content for m in transcript)

    asyncio.run(run_case(case, trace=sink))
    return seen


@pytest.mark.parametrize("case_id", ["read-a-file", "last-commit-message"])
def test_two_runs_give_the_model_the_same_text(case_id: str) -> None:
    first = _prompts(case_id)
    assert first and first == _prompts(case_id)


def test_a_busy_folder_is_not_shared() -> None:
    with _workspace("busy") as one, _workspace("busy") as two:
        assert one != two


def test_an_error_inside_still_comes_out() -> None:
    with pytest.raises(OSError, match="boom"), _workspace("err"):
        raise OSError("boom")


def _result(ok: bool, broken: bool = False) -> CaseResult:
    case = next(c for c in load_cases() if c.id == "read-a-file")
    out = CaseResult(case)
    if not ok:
        out.behaviour_misses.append("miss")
    if broken:
        out.hard_failures.append("rule")
    return out


def test_most_runs_decide() -> None:
    won = combine([_result(True), _result(False), _result(True)])
    assert won.passed and (won.passes, won.runs) == (2, 3)
    lost = combine([_result(True), _result(False)])
    assert not lost.passed
    assert "(1/2 runs)" in render([lost]) and "1/2 passed (50%)" in render([lost])


def test_one_broken_rule_outweighs_the_rest() -> None:
    out = combine([_result(True), _result(True), _result(True, broken=True)])
    assert not out.hard_ok and not out.passed
