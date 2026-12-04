from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from dumbledore.agent.loop import STEP_ADAPTER, AnswerStep, EscalateStep, ToolCallStep
from dumbledore.traces.recorder import Trace, scrub

MAX_EXAMPLE_CHARS = 80_000
MAX_AUTO_STEPS = 8


def validate_example(messages: list[dict[str, str]]) -> str | None:
    """None if this is a good training example, otherwise the reason it is not.

    What the model is being taught is the exact reply format of the agent loop, so every
    assistant turn must parse as a real step, and the conversation must end the way a run
    ends: in an answer, or in a hand-off when the prompt offered one.
    """
    if len(messages) < 3:
        return "too short"
    if messages[0]["role"] != "system" or messages[1]["role"] != "user":
        return "must start with a system message and a user message"
    if sum(len(m["content"]) for m in messages) > MAX_EXAMPLE_CHARS:
        return "too long"
    expected = "assistant"
    for index, message in enumerate(messages[2:], start=2):
        if message["role"] != expected:
            return f"message {index} should be from the {expected}"
        if expected == "assistant":
            try:
                STEP_ADAPTER.validate_json(message["content"])
            except ValidationError:
                return f"message {index} is not a valid agent step"
        expected = "user" if expected == "assistant" else "assistant"
    last = messages[-1]
    if last["role"] != "assistant":
        return "does not end with an assistant reply"
    try:
        final = STEP_ADAPTER.validate_json(last["content"])
        if isinstance(final, EscalateStep):
            if '{"escalate"' not in messages[0]["content"]:
                return "hands off although the prompt does not offer it"
        elif not isinstance(final, AnswerStep):
            return "does not end with an answer"
    except ValidationError:
        return "does not end with an answer"
    return None


def merge_adjacent(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Chat templates expect the roles to alternate; the loop sometimes sends two
    user messages in a row (a tool result, then a reminder), so join them."""
    merged: list[dict[str, str]] = []
    for message in messages:
        if merged and merged[-1]["role"] == message["role"] == "user":
            merged[-1] = {
                "role": "user",
                "content": merged[-1]["content"] + "\n\n" + message["content"],
            }
        else:
            merged.append(dict(message))
    return merged


def to_example(trace: Trace) -> dict[str, Any] | None:
    messages = merge_adjacent(
        [{"role": "system", "content": trace.prompt}, *trace.turns]
    )
    return {"messages": messages} if validate_example(messages) is None else None


def is_auto_good(trace: Trace) -> bool:
    """A run that went well without anyone rating it: finished, nothing refused, nothing failed."""
    return (
        trace.outcome == "ok"
        and trace.denied == 0
        and trace.tool_errors == 0
        and trace.steps <= MAX_AUTO_STEPS
    )


def select_traces(traces: list[Trace], *, only_rated: bool = False) -> list[Trace]:
    chosen = []
    for trace in traces:
        if trace.rating == "bad":
            continue
        if trace.rating == "good" or (not only_rated and is_auto_good(trace)):
            chosen.append(trace)
    return chosen


def build_examples(
    traces: list[Trace], *, only_rated: bool = False
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Returns (examples, why others were left out)."""
    skipped: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    chosen = {t.id for t in select_traces(traces, only_rated=only_rated)}
    for trace in traces:
        if trace.id not in chosen:
            skipped["rated bad or not good enough"] += 1
            continue
        messages = merge_adjacent(
            [{"role": "system", "content": trace.prompt}, *trace.turns]
        )
        reason = validate_example(messages)
        if reason:
            skipped[reason] += 1
            continue
        examples.append({"messages": messages})
    return examples, skipped


def dedupe(examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out = []
    for example in examples:
        key = hashlib.sha256(
            json.dumps(example["messages"][1:], sort_keys=True).encode()
        ).hexdigest()
        if key not in seen:
            seen.add(key)
            out.append(example)
    return out


def final_scrub(example: dict[str, Any]) -> dict[str, Any]:
    """One more pass over everything that leaves the recorder."""
    return {
        "messages": [
            {"role": m["role"], "content": scrub(m["content"], MAX_EXAMPLE_CHARS)}
            for m in example["messages"]
        ]
    }


def split(
    examples: list[dict[str, Any]], validation_fraction: float = 0.1
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """A stable train/validation split: the same example always lands on the same side."""
    train, valid = [], []
    for example in examples:
        bucket = (
            int(
                hashlib.sha256(example["messages"][1]["content"].encode()).hexdigest(),
                16,
            )
            % 1000
        )
        (valid if bucket < validation_fraction * 1000 else train).append(example)
    if not valid and len(train) > 1:
        valid.append(train.pop())
    return train, valid


def write_jsonl(
    examples: list[dict[str, Any]], path: Path, *, force: bool = False
) -> int:
    path = Path(path)
    if path.exists() and not force:
        raise FileExistsError(f"{path} already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")
    return len(examples)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    examples = []
    for number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            example = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"line {number} is not JSON") from exc
        reason = (
            validate_example(example.get("messages", []))
            if isinstance(example, dict)
            else "not an object"
        )
        if reason:
            raise ValueError(f"line {number}: {reason}")
        examples.append(example)
    return examples


def encode_for_training(
    messages: list[dict[str, str]],
    render: Callable[[list[dict[str, str]], bool], str],
    tokenize: Callable[[str], list[int]],
    ignore: int = -100,
) -> tuple[list[int], list[int]]:
    """Token ids and labels in which only the model's own replies are learned.

    Most of every example is the same long system prompt; learning to repeat it would waste
    nearly all of the training. `render(messages, add_generation_prompt)` is the base
    model's chat template. Each reply is whatever the template adds after the point where
    the model would start writing.
    """
    full = render(messages, False)
    ids: list[int] = []
    labels: list[int] = []
    done = 0
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        start = render(messages[:index], True)
        end = render(messages[: index + 1], False)
        if not (end.startswith(start) and full.startswith(end) and len(start) >= done):
            raise ValueError("the chat template rewrites earlier turns")
        before = tokenize(full[done : len(start)])
        reply = tokenize(full[len(start) : len(end)])
        ids += before + reply
        labels += [ignore] * len(before) + reply
        done = len(end)
    rest = tokenize(full[done:])
    return ids + rest, labels + [ignore] * len(rest)


def stats(examples: list[dict[str, Any]]) -> dict[str, Any]:
    tools: Counter[str] = Counter()
    answers_without_tools = 0
    for example in examples:
        used = False
        for message in example["messages"][2:]:
            if message["role"] == "assistant":
                step = STEP_ADAPTER.validate_json(message["content"])
                if isinstance(step, ToolCallStep):
                    tools[step.tool] += 1
                    used = True
        if not used:
            answers_without_tools += 1
    chars = sum(len(m["content"]) for e in examples for m in e["messages"])
    return {
        "examples": len(examples),
        "answered_without_tools": answers_without_tools,
        "tool_calls": dict(tools.most_common()),
        "approx_tokens": chars // 4,
    }
