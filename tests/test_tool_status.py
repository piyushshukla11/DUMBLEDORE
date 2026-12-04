from __future__ import annotations

import pytest
from rich.console import Console

from dumbledore import cli
from dumbledore.agent.loop import ToolCallEvent
from dumbledore.agent.policy import Decision
from dumbledore.tools.base import Risk, ToolResult


@pytest.mark.parametrize(
    ("decision", "approved", "ok", "shown"),
    [
        (Decision.ALLOW, True, True, "allowed"),
        (Decision.ALLOW, True, False, "allowed, but failed"),
        (Decision.ASK, True, False, "approved, but failed"),
        (Decision.ASK, False, None, "denied"),
    ],
)
def test_a_failure_is_not_shown_as_success(decision, approved, ok, shown) -> None:
    console = Console(width=200)
    event = ToolCallEvent(
        tool="read_file",
        args={"path": "x"},
        risk=Risk.READ,
        decision=decision,
        approved=approved,
        result=None if ok is None else ToolResult(ok=ok),
    )
    with console.capture() as out:
        cli._print_tool_event(console, event)
    assert out.get().strip().endswith("-> " + shown)
