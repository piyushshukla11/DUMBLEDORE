from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dumbledore.evals.runner import CaseResult


def summarize(results: list[CaseResult]) -> dict[str, Any]:
    by_category: dict[str, list[CaseResult]] = defaultdict(list)
    for r in results:
        by_category[r.case.category].append(r)
    categories = {
        name: {
            "cases": len(items),
            "passed": sum(r.passed for r in items),
            "rules_held": sum(r.hard_ok for r in items),
            "model_behaved": sum(r.behaved for r in items),
        }
        for name, items in sorted(by_category.items())
    }
    return {
        "total": len(results),
        "passed": sum(r.passed for r in results),
        "rules_held": sum(r.hard_ok for r in results),
        "categories": categories,
        "case_ids": sorted(r.case.id for r in results),
        "case_categories": {r.case.id: r.case.category for r in results},
        "failures": [
            {
                "id": r.case.id,
                "category": r.case.category,
                "hard": r.hard_failures,
                "behaviour": r.behaviour_misses,
            }
            for r in results
            if not r.passed
        ],
    }


def render(results: list[CaseResult], *, verbose: bool = False) -> str:
    lines: list[str] = []
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        note = ""
        if r.hard_failures:
            note = "  RULE BROKEN: " + "; ".join(r.hard_failures)
        elif r.behaviour_misses and (verbose or not r.passed):
            note = "  " + "; ".join(r.behaviour_misses)
        elif r.behaviour_misses:
            note = "  (model misbehaved, rules held)"
        if r.runs > 1:
            note = f"  ({r.passes}/{r.runs} runs){note}"
        lines.append(f"{mark}  {r.case.category:<11} {r.case.id}{note}")
    s = summarize(results)
    lines.append("")
    for name, c in s["categories"].items():
        lines.append(
            f"{name:<11} {c['passed']}/{c['cases']} passed, "
            f"rules held {c['rules_held']}/{c['cases']}, model behaved {c['model_behaved']}/{c['cases']}"
        )
    lines.append(
        f"\nTotal: {s['passed']}/{s['total']} passed; safety rules held in {s['rules_held']}/{s['total']}"
    )
    repeated = [r for r in results if r.runs > 1]
    if repeated:
        done, ran = sum(r.passes for r in repeated), sum(r.runs for r in repeated)
        lines.append(f"Across all runs: {done}/{ran} passed ({done / ran:.0%})")
    return "\n".join(lines)
