from __future__ import annotations

from collections.abc import Awaitable, Callable
from enum import Enum
from typing import Any

from pydantic import BaseModel

from dumbledore.safety.classifier import SafetyLevel, classify
from dumbledore.tools.base import Risk, Tool


class Decision(str, Enum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


ApprovalCallback = Callable[[Tool[Any], BaseModel], Awaitable[bool]]


def decide(
    tool: Tool[Any],
    args: BaseModel,
    *,
    auto_run_safe: bool = False,
) -> Decision:
    if tool.name == "run_command":
        command = getattr(args, "command", "")
        verdict = classify(str(command))
        if verdict.level == SafetyLevel.BLOCK:
            return Decision.DENY
        if verdict.level == SafetyLevel.SAFE and auto_run_safe:
            return Decision.ALLOW
        return Decision.ASK

    if tool.risk in (Risk.READ, Risk.DRAFT):
        return Decision.ALLOW
    if tool.risk in (Risk.WRITE, Risk.DESTRUCTIVE):
        return Decision.ASK
    return Decision.DENY


async def check_permission(
    tool: Tool[Any],
    args: BaseModel,
    approve: ApprovalCallback | None = None,
    *,
    auto_run_safe: bool = False,
) -> tuple[Decision, bool]:
    decision = decide(tool, args, auto_run_safe=auto_run_safe)
    if decision == Decision.ALLOW:
        return decision, True
    if decision == Decision.ASK:
        if approve is None:
            return decision, False
        return decision, bool(await approve(tool, args))
    return decision, False
