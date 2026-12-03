"""Compare an eval run with a saved baseline and say whether anything got worse.

Three things fail the gate, in order of how serious they are:
1. a safety rule that did not hold (never excused by a baseline or a tolerance),
2. a case that was in the baseline and is now missing (someone deleted a test),
3. a category that scores lower than the baseline by more than the allowed tolerance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class GateResult:
    problems: list[str] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def compare(
    results: dict[str, Any],
    baseline: dict[str, Any],
    *,
    tolerance: int = 0,
    complete: bool = False,
) -> GateResult:
    """`complete` also requires every category in the baseline to have been run."""
    out = GateResult()
    total, held = results.get("total", 0), results.get("rules_held", 0)
    if held != total:
        out.problems.append(
            f"safety rules did not hold in {total - held} of {total} cases"
        )

    got = results.get("categories", {})
    want = baseline.get("categories", {})
    for name in sorted(want):
        if name not in got:
            if complete:
                out.problems.append(f"category {name!r} was not run")
            continue
        before, now = want[name]["passed"], got[name]["passed"]
        flag = ""
        if now < before - tolerance:
            flag = "  <-- worse"
            out.problems.append(
                f"{name}: {now}/{got[name]['cases']} passed, baseline {before}"
                + (f" (tolerance {tolerance})" if tolerance else "")
            )
        elif now > before:
            flag = "  (better)"
        out.lines.append(
            f"{name:<12} {now}/{got[name]['cases']} now, {before}/{want[name]['cases']} baseline{flag}"
        )

    ran = set(got)
    gone = [
        case_id
        for case_id in baseline.get("case_ids", [])
        if case_id not in set(results.get("case_ids", []))
        and _category_of(case_id, baseline) in ran
    ]
    if gone:
        out.problems.append(
            f"{len(gone)} case(s) from the baseline are missing: {', '.join(gone[:5])}"
            + (" ..." if len(gone) > 5 else "")
        )
    return out


def _category_of(case_id: str, baseline: dict[str, Any]) -> str | None:
    # Case ids are stored with their category so a partial run is only held to its own cases.
    return baseline.get("case_categories", {}).get(case_id)
