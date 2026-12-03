from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from dumbledore.agent.loop import MAX_PLANS, MAX_REPEATS, build_system_prompt, run_agent
from dumbledore.llm import ChatMessage
from dumbledore.tools.base import ToolRegistry
from dumbledore.tools.builtin import register_builtin_tools


class Scripted:
    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self.replies = [json.dumps(r) for r in replies]
        self.seen: list[list[ChatMessage]] = []

    async def chat(
        self,
        messages: Sequence[ChatMessage | dict[str, str]],
        *,
        response_schema: type[BaseModel] | dict[str, Any] | None = None,
        schema_name: str | None = None,
    ) -> str:
        self.seen.append(
            [m if isinstance(m, ChatMessage) else ChatMessage(**m) for m in messages]
        )
        if not self.replies:
            raise AssertionError("script ran out")
        return self.replies.pop(0)


def registry(tmp: Path) -> ToolRegistry:
    return register_builtin_tools(ToolRegistry(), allowed_roots=[tmp])


def call(tool: str, **args: Any) -> dict[str, Any]:
    return {"tool": tool, "args": args}


def run(llm: Scripted, tmp: Path, **kw):
    return asyncio.run(run_agent("go", llm=llm, registry=registry(tmp), **kw))


def test_the_prompt_offers_planning_and_warns_against_repeats(tmp_path: Path) -> None:
    prompt = build_system_prompt(registry(tmp_path))
    assert '"plan"' in prompt and "do not repeat the same call" in prompt


def test_a_plan_is_recorded_shown_and_does_not_use_a_step(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hello")
    shown: list[list[str]] = []
    llm = Scripted(
        [
            {"plan": ["read a.txt", "report"]},
            call("read_file", path=str(tmp_path / "a.txt")),
            {"answer": "it says hello"},
        ]
    )
    result = run(llm, tmp_path, on_plan=shown.append, max_steps=2)
    assert (
        result.ok
        and result.plan == ["read a.txt", "report"]
        and shown == [["read a.txt", "report"]]
    )
    assert result.steps == 2 and not result.partial  # the plan was free
    assert any("Plan noted" in m.content for m in llm.seen[1])


def test_plans_are_cleaned_and_limited(tmp_path: Path) -> None:
    llm = Scripted(
        [{"plan": ["a\n\n   b\x07" + "x" * 500]}, {"answer": "ok"}, {"answer": "ok"}]
    )
    result = run(llm, tmp_path)
    assert len(result.plan[0]) <= 200 and "\n" not in result.plan[0]
    too_long = Scripted(
        [{"plan": [str(i) for i in range(9)]}, {"answer": "x"}, {"answer": "y"}]
    )
    assert run(
        too_long, tmp_path
    ).ok  # an oversized plan is a bad reply, retried once, then answered


def test_replanning_is_capped(tmp_path: Path) -> None:
    replies: list[dict[str, Any]] = [
        {"plan": ["again"]} for _ in range(MAX_PLANS + 1)
    ] + [{"answer": "done"}, {"answer": "done"}]
    llm = Scripted(replies)
    result = run(llm, tmp_path, max_steps=MAX_PLANS + 4)
    assert result.ok and result.plan == ["again"]
    assert any("already planned" in m.content for turn in llm.seen for m in turn)


def test_an_exact_repeat_is_not_run_twice_and_a_third_stops(tmp_path: Path) -> None:
    llm = Scripted([call("list_dir", path=str(tmp_path))] * MAX_REPEATS)
    result = run(llm, tmp_path, max_steps=10)
    assert not result.ok and "repeating the same list_dir" in (result.error or "")
    assert len(result.events) == 1  # executed once; the repeat was refused, not run
    assert any("exact list_dir call" in m.content for turn in llm.seen for m in turn)


def test_a_repeat_can_be_recovered_from(tmp_path: Path) -> None:
    llm = Scripted(
        [
            call("list_dir", path=str(tmp_path)),
            call("list_dir", path=str(tmp_path)),
            {"answer": "empty folder"},
        ]
    )
    result = run(llm, tmp_path)
    assert result.ok and result.answer == "empty folder" and len(result.events) == 1


def test_different_arguments_are_not_a_repeat(tmp_path: Path) -> None:
    (tmp_path / "x").mkdir()
    llm = Scripted(
        [
            call("list_dir", path=str(tmp_path)),
            call("list_dir", path=str(tmp_path / "x")),
            {"answer": "ok"},
        ]
    )
    assert len(run(llm, tmp_path).events) == 2


def test_a_failed_tool_comes_back_with_a_nudge_outside_the_frame(
    tmp_path: Path,
) -> None:
    llm = Scripted(
        [
            call("read_file", path=str(tmp_path / "missing.txt")),
            {"answer": "no such file"},
        ]
    )
    run(llm, tmp_path)
    feedback = llm.seen[1][-1].content
    assert feedback.index("</tool_output>") < feedback.index(
        "Do not repeat it unchanged"
    )


def test_a_successful_tool_gets_no_nudge(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("x")
    llm = Scripted([call("read_file", path=str(tmp_path / "a.txt")), {"answer": "ok"}])
    run(llm, tmp_path)
    assert "Do not repeat it unchanged" not in llm.seen[1][-1].content


def test_running_out_of_steps_gives_a_best_effort_answer(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "b.txt").write_text("y")
    llm = Scripted(
        [
            call("read_file", path=str(tmp_path / "a.txt")),
            call("read_file", path=str(tmp_path / "b.txt")),
            {"answer": "I read a.txt and b.txt but did not finish the summary."},
        ]
    )
    result = run(llm, tmp_path, max_steps=2)
    assert result.ok and result.partial and "did not finish" in result.answer
    assert "out of steps" in llm.seen[2][-1].content


def test_a_best_effort_reply_that_is_not_an_answer_is_still_an_error(
    tmp_path: Path,
) -> None:
    (tmp_path / "a.txt").write_text("x")
    llm = Scripted(
        [
            call("read_file", path=str(tmp_path / "a.txt")),
            call("list_dir", path=str(tmp_path)),
            call("list_dir", path=str(tmp_path / ".")),
        ]
    )
    result = run(llm, tmp_path, max_steps=2)
    assert (
        not result.ok
        and "Reached max steps (2)" in (result.error or "")
        and not result.partial
    )


def test_the_best_effort_call_cannot_run_a_tool(tmp_path: Path) -> None:
    marker = tmp_path / "made.txt"
    llm = Scripted(
        [
            call("list_dir", path=str(tmp_path)),
            call("write_file", path=str(marker), content="x"),
        ]
    )
    result = run(llm, tmp_path, max_steps=1)
    assert not result.ok and not marker.exists()


class Recorder(Scripted):
    """Also remembers which response schema each request carried."""

    def __init__(self, replies: list[dict[str, Any]]) -> None:
        super().__init__(replies)
        self.schemas: list[Any] = []

    async def chat(self, messages, *, response_schema=None, schema_name=None) -> str:
        self.schemas.append(response_schema)
        return await super().chat(
            messages, response_schema=response_schema, schema_name=schema_name
        )


def _offers_plan(schema: Any) -> bool:
    return '"plan"' in json.dumps(schema)


def test_one_plan_is_enough_the_next_reply_cannot_be_a_plan(tmp_path: Path) -> None:
    for constrain in (False, True):
        (tmp_path / "a.txt").write_text("hi")
        llm = Recorder(
            [
                {"plan": ["read it"]},
                call("read_file", path=str(tmp_path / "a.txt")),
                {"answer": "hi"},
            ]
        )
        assert run(llm, tmp_path, constrain=constrain).ok
        assert _offers_plan(llm.schemas[0])
        assert not any(_offers_plan(s) for s in llm.schemas[1:]), constrain


def test_an_answer_after_a_plan_but_before_any_tool_is_sent_back_once(
    tmp_path: Path,
) -> None:
    (tmp_path / "a.txt").write_text("real content")
    shown: list[str] = []
    llm = Scripted(
        [
            {"plan": ["read a.txt"]},
            {"answer": "made-up files: x.py, y.py"},
            call("read_file", path=str(tmp_path / "a.txt")),
            {"answer": "it says real content"},
        ]
    )
    result = run(llm, tmp_path, on_token=shown.append)
    assert result.ok and result.answer == "it says real content"
    assert len(result.events) == 1
    assert any("have not used any tool" in m.content for turn in llm.seen for m in turn)


def test_the_nudge_happens_once_and_a_second_answer_is_accepted(tmp_path: Path) -> None:
    llm = Scripted(
        [{"plan": ["look"]}, {"answer": "no idea"}, {"answer": "I cannot find out"}]
    )
    result = run(llm, tmp_path)
    assert result.ok and result.answer == "I cannot find out" and not result.events


def test_an_answer_without_any_plan_is_never_nudged(tmp_path: Path) -> None:
    llm = Scripted([{"answer": "hello"}])
    assert run(llm, tmp_path).answer == "hello"
    assert len(llm.seen) == 1
