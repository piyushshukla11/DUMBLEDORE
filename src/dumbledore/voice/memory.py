"""What was said and done earlier in one spoken conversation.

Each spoken request used to start from nothing, so "where is the file you just made"
got "which file?". The last few turns are sent along with the next request, in the same
form the agent loop uses for its own steps, and forgotten when the conversation ends.
"""

from __future__ import annotations

import json
from collections.abc import Iterable

from dumbledore.agent.loop import ToolCallEvent, escape_tool_output
from dumbledore.llm import ChatMessage

MAX_TURNS = 4
# Kept short: every character is read again by the model on the next request.
MAX_CHARS = 4000
OUTPUT_CHARS = 400


def _frame(event: ToolCallEvent) -> str:
    if not event.approved:
        body, ok = "not run: the user said no", "false"
    elif event.result is None:
        body, ok = "not run", "false"
    else:
        result = event.result
        text = result.output if result.ok else f"error: {result.error}"
        body, ok = escape_tool_output(text[:OUTPUT_CHARS]), str(result.ok).lower()
    return f'<tool_output tool="{event.tool}" ok="{ok}">\n{body}\n</tool_output>'


class Conversation:
    def __init__(self, max_turns: int = MAX_TURNS, max_chars: int = MAX_CHARS) -> None:
        self.max_turns = max_turns
        self.max_chars = max_chars
        self._turns: list[list[ChatMessage]] = []

    def add(self, said: str, reply: str, events: Iterable[ToolCallEvent] = ()) -> None:
        said = said.strip()
        if not said:
            return
        turn = [ChatMessage(role="user", content=said)]
        for event in events:
            step = {"tool": event.tool, "args": event.args}
            turn.append(ChatMessage(role="assistant", content=json.dumps(step)))
            turn.append(ChatMessage(role="user", content=_frame(event)))
        turn.append(
            ChatMessage(role="assistant", content=json.dumps({"answer": reply}))
        )
        self._turns.append(turn)
        del self._turns[: -self.max_turns]
        while len(self._turns) > 1 and self._size() > self.max_chars:
            self._turns.pop(0)

    def _size(self) -> int:
        return sum(len(m.content) for turn in self._turns for m in turn)

    def messages(self) -> list[ChatMessage]:
        return [message for turn in self._turns for message in turn]

    def clear(self) -> None:
        self._turns.clear()

    def __len__(self) -> int:
        return len(self._turns)
