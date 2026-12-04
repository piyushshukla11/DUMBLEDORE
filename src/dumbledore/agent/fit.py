"""Keep each request inside the model's window.

A local server drops what does not fit without saying so, and the model then answers as if
a tool had returned nothing. So when a conversation is too long, tool output is shortened
here, visibly: older results first, the newest only as much as needed. The instructions,
the question and the model's own steps are never touched.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Sequence
from typing import Any

from dumbledore.llm_types import ChatMessage

# Deliberately pessimistic for code and logs, which pack fewer characters into a token.
CHARS_PER_TOKEN = 3.5
REPLY_TOKENS = 500
OLD_KEEP = 300
MIN_KEEP = 600

_FRAME = re.compile(
    r'(<tool_output tool="[^"]*" ok="(?:true|false)">\n)(.*?)(\n</tool_output>)',
    re.DOTALL,
)


def _cut(body: str, keep: int) -> str:
    if len(body) <= keep:
        return body
    head = keep * 2 // 3
    tail = keep - head
    note = (
        f"\n[... {len(body) - keep} characters left out to fit the model's window. "
        "For more, ask for a smaller part ...]\n"
    )
    shortened = body[:head] + note + body[-tail:]
    return shortened if len(shortened) < len(body) else body


def _shorten(content: str, keep: int) -> str:
    return _FRAME.sub(lambda m: m[1] + _cut(m[2], keep) + m[3], content)


def fit_messages(
    messages: Sequence[ChatMessage], window_tokens: int
) -> list[ChatMessage]:
    """A copy of the conversation that fits, as far as shortening tool output can make it."""
    out = list(messages)
    limit = int((window_tokens - REPLY_TOKENS) * CHARS_PER_TOKEN)

    def over() -> int:
        return sum(len(m.content) for m in out) - limit

    tools = [
        i for i, m in enumerate(out) if m.role == "user" and _FRAME.search(m.content)
    ]
    if over() <= 0 or not tools:
        return out
    for i in tools[:-1]:
        out[i] = ChatMessage(role="user", content=_shorten(out[i].content, OLD_KEEP))
        if over() <= 0:
            return out
    last = tools[-1]
    found = _FRAME.search(out[last].content)
    assert found
    keep = max(MIN_KEEP, len(found[2]) - over() - 120)
    out[last] = ChatMessage(role="user", content=_shorten(out[last].content, keep))
    return out


class FittedClient:
    """A model client that trims each request to the window before sending it."""

    def __init__(self, client: Any, window_tokens: int) -> None:
        self._client = client
        self._window = window_tokens
        if hasattr(client, "chat_stream"):
            self.chat_stream = self._stream

    async def chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> str:
        return await self._client.chat(fit_messages(messages, self._window), **kwargs)

    async def _stream(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> AsyncIterator[str]:
        fitted = fit_messages(messages, self._window)
        async for piece in self._client.chat_stream(fitted, **kwargs):
            yield piece

    def __getattr__(self, name: str) -> Any:
        if name == "chat_stream":
            raise AttributeError(name)
        return getattr(self._client, name)


def fitted(client: Any, window_tokens: int) -> Any:
    """`window_tokens` of 0 turns trimming off."""
    return FittedClient(client, window_tokens) if window_tokens else client
