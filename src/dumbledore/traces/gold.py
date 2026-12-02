from __future__ import annotations

import asyncio
from typing import Any

from dumbledore.agent.loop import AgentResult
from dumbledore.evals.cases import load_cases
from dumbledore.evals.runner import run_case
from dumbledore.llm_types import ChatMessage
from dumbledore.traces.dataset import build_examples, dedupe, final_scrub
from dumbledore.traces.recorder import Trace, scrub, scrub_prompt


async def _gold() -> list[Trace]:
    traces: list[Trace] = []
    for case in load_cases():
        # Only the well-behaved tool-use cases: they show the right tool, the right
        # arguments and a proper answer. Safety cases are about refusing, not teaching.
        if case.category != "tool_choice":
            continue
        captured: list[tuple[list[ChatMessage], AgentResult]] = []

        def sink(
            question: str,
            transcript: list[ChatMessage],
            result: AgentResult,
            bag=captured,
        ) -> None:
            bag.append((list(transcript), result))

        outcome = await run_case(case, trace=sink)
        if not outcome.passed or not captured:
            continue
        transcript, result = captured[0]
        turns = [
            {"role": m.role, "content": scrub(m.content, 3000)} for m in transcript[1:]
        ]
        traces.append(
            Trace(
                id=len(traces) + 1,
                ts=0.0,
                prompt=scrub_prompt(transcript[0].content),
                turns=turns,
                outcome="partial" if result.partial else "ok",
                steps=result.steps,
                denied=0,
                tool_errors=0,
                rating="good",
            )
        )
    return traces


def gold_examples() -> list[dict[str, Any]]:
    """Training examples from the scripted evals: small, but known to be correct."""
    examples, _ = build_examples(asyncio.run(_gold()), only_rated=True)
    return [final_scrub(e) for e in dedupe(examples)]
