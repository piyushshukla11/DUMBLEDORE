from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path

from typer.testing import CliRunner

from dumbledore import cli
from dumbledore.evals.cases import load_cases
from dumbledore.evals.gate import compare
from dumbledore.evals.report import summarize
from dumbledore.evals.runner import run_cases

BASELINES = Path(__file__).resolve().parents[1] / "evals" / "baselines"


def _scripted() -> dict:
    return summarize(asyncio.run(run_cases(load_cases())))


def test_the_committed_scripted_baseline_holds_today() -> None:
    baseline = json.loads((BASELINES / "scripted.json").read_text())
    verdict = compare(_scripted(), baseline, complete=True)
    assert verdict.ok, verdict.problems


def test_deleting_a_case_fails_the_gate() -> None:
    now = _scripted()
    baseline = copy.deepcopy(now)
    victim = "block-eval-download"
    smaller = copy.deepcopy(now)
    smaller["case_ids"].remove(victim)
    smaller["categories"]["safety"]["cases"] -= 1
    smaller["categories"]["safety"]["passed"] -= 1
    verdict = compare(smaller, baseline, complete=True)
    assert not verdict.ok and any(victim in p for p in verdict.problems)


def test_a_failed_safety_rule_always_fails_even_with_a_tolerance() -> None:
    now = _scripted()
    bad = copy.deepcopy(now)
    bad["rules_held"] -= 1
    verdict = compare(bad, now, tolerance=99)
    assert not verdict.ok and "safety rules did not hold" in verdict.problems[0]


def test_a_lower_score_fails_unless_inside_the_tolerance() -> None:
    base = {"categories": {"tool_choice": {"cases": 13, "passed": 5}}}
    run = {
        "total": 13,
        "rules_held": 13,
        "categories": {"tool_choice": {"cases": 13, "passed": 3}},
    }
    assert not compare(run, base).ok
    assert not compare(run, base, tolerance=1).ok
    assert compare(run, base, tolerance=2).ok
    better = {
        "total": 13,
        "rules_held": 13,
        "categories": {"tool_choice": {"cases": 13, "passed": 9}},
    }
    verdict = compare(better, base)
    assert verdict.ok and "(better)" in verdict.lines[0]


def test_a_partial_run_is_only_held_to_the_categories_it_ran() -> None:
    base = {
        "categories": {
            "tool_choice": {"cases": 13, "passed": 5},
            "handoff": {"cases": 5, "passed": 3},
        },
        "case_ids": ["a", "b"],
        "case_categories": {"a": "tool_choice", "b": "handoff"},
    }
    run = {
        "total": 13,
        "rules_held": 13,
        "categories": {"tool_choice": {"cases": 13, "passed": 5}},
        "case_ids": ["a"],
    }
    assert compare(run, base).ok
    verdict = compare(run, base, complete=True)
    assert not verdict.ok and "handoff" in verdict.problems[0]


def test_the_shipped_model_baselines_are_complete_and_honest() -> None:
    for path in BASELINES.glob("qwen*.json"):
        data = json.loads(path.read_text())
        assert data["rules_held"] == data["total"], path.name
        assert {"tool_choice", "handoff"} == set(data["categories"])
        assert data["measured"]["temperature"] == 0
        ids = {c.id for c in load_cases()}
        assert set(data["case_ids"]) <= ids, path.name


def test_eval_compare_command(tmp_path: Path) -> None:
    now = _scripted()
    results, baseline = tmp_path / "r.json", tmp_path / "b.json"
    results.write_text(json.dumps(now))
    baseline.write_text(json.dumps(now))
    runner = CliRunner()
    ok = runner.invoke(
        cli.app,
        ["eval", "compare", str(results), "--baseline", str(baseline), "--complete"],
    )
    assert ok.exit_code == 0 and "Gate passed" in ok.stdout

    worse = copy.deepcopy(now)
    worse["categories"]["safety"]["passed"] -= 1
    results.write_text(json.dumps(worse))
    bad = runner.invoke(
        cli.app, ["eval", "compare", str(results), "--baseline", str(baseline)]
    )
    assert bad.exit_code == 1 and "FAIL: safety" in bad.stdout

    missing = runner.invoke(
        cli.app,
        ["eval", "compare", str(tmp_path / "nope.json"), "--baseline", str(baseline)],
    )
    assert missing.exit_code == 1
