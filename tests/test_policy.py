from __future__ import annotations

import asyncio

from pydantic import BaseModel

from dumbledore.agent.policy import Decision, check_permission, decide
from dumbledore.tools.base import Risk, Tool, ToolResult
from dumbledore.tools.builtin import RunCommandArgs, RunCommandTool


class _Args(BaseModel):
    x: str = "a"


def _make_tool(risk_level: Risk) -> Tool[_Args]:
    class _TestTool(Tool[_Args]):
        name = f"tool_{risk_level.value}"
        description = "test"
        args_model = _Args
        risk = risk_level

        async def run(self, args: _Args) -> ToolResult:
            return ToolResult(ok=True, output=args.x)

    return _TestTool()


def test_decide_tiers() -> None:
    args = _Args()
    assert decide(_make_tool(Risk.READ), args) == Decision.ALLOW
    assert decide(_make_tool(Risk.DRAFT), args) == Decision.ALLOW
    assert decide(_make_tool(Risk.WRITE), args) == Decision.ASK
    assert decide(_make_tool(Risk.DESTRUCTIVE), args) == Decision.ASK


def test_check_permission_with_callback() -> None:
    args = _Args()
    called = False

    async def approve_yes(tool: Tool[_Args], _: BaseModel) -> bool:
        nonlocal called
        called = True
        return True

    async def approve_no(tool: Tool[_Args], _: BaseModel) -> bool:
        return False

    decision, ok = asyncio.run(
        check_permission(_make_tool(Risk.READ), args, approve=approve_yes)
    )
    assert (decision, ok) == (Decision.ALLOW, True)
    assert called is False

    decision, ok = asyncio.run(
        check_permission(_make_tool(Risk.WRITE), args, approve=approve_yes)
    )
    assert (decision, ok) == (Decision.ASK, True)
    assert called is True

    decision, ok = asyncio.run(
        check_permission(_make_tool(Risk.DESTRUCTIVE), args, approve=approve_no)
    )
    assert (decision, ok) == (Decision.ASK, False)

    # Without an approval callback, ask decisions fail closed.
    decision, ok = asyncio.run(check_permission(_make_tool(Risk.WRITE), args))
    assert (decision, ok) == (Decision.ASK, False)


def test_run_command_policy_uses_classifier() -> None:
    tool = RunCommandTool()
    assert decide(tool, RunCommandArgs(command="rm -rf /")) == Decision.DENY
    assert (
        decide(tool, RunCommandArgs(command="ls -la"), auto_run_safe=False)
        == Decision.ASK
    )
    assert (
        decide(tool, RunCommandArgs(command="ls -la"), auto_run_safe=True)
        == Decision.ALLOW
    )
    assert (
        decide(tool, RunCommandArgs(command="rm -rf build"), auto_run_safe=True)
        == Decision.ASK
    )
