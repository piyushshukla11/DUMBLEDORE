from __future__ import annotations

import asyncio

from dumbledore.agent.fit import FittedClient, fit_messages, fitted
from dumbledore.llm_types import ChatMessage


def _tool(body: str) -> ChatMessage:
    return ChatMessage(
        role="user",
        content=f'<tool_output tool="read_file" ok="true">\n{body}\n</tool_output>\n(note)',
    )


def _chat(*tools: ChatMessage) -> list[ChatMessage]:
    out = [
        ChatMessage(role="system", content="S" * 8000),
        ChatMessage(role="user", content="question"),
    ]
    for tool in tools:
        out += [ChatMessage(role="assistant", content='{"tool": "x"}'), tool]
    return out


def _size(messages: list[ChatMessage]) -> int:
    return sum(len(m.content) for m in messages)


def test_a_short_conversation_is_left_alone() -> None:
    chat = _chat(_tool("small"))
    assert fit_messages(chat, 4096) == chat


def test_the_newest_result_keeps_its_start_and_end_and_its_frame() -> None:
    chat = _chat(_tool("FIRST " + "x" * 30000 + " LAST"))
    out = fit_messages(chat, 4096)
    assert _size(out) <= int((4096 - 500) * 3.5)
    text = out[-1].content
    assert "FIRST" in text and "LAST" in text and "left out" in text
    assert text.startswith("<tool_output") and text.endswith("</tool_output>\n(note)")
    assert out[:-1] == chat[:-1]
    assert len(chat[-1].content) > 30000  # the caller's copy is untouched


def test_older_results_shrink_first() -> None:
    chat = _chat(_tool("a" * 3000), _tool("b" * 3000))
    out = fit_messages(chat, 4096)
    assert len(out[3].content) < 600
    assert out[5].content == chat[5].content


def test_instructions_and_question_are_never_cut() -> None:
    chat = _chat(_tool("y" * 9000))
    chat[0] = ChatMessage(role="system", content="S" * 20000)
    out = fit_messages(chat, 4096)
    assert out[:2] == chat[:2]
    assert len(out[-1].content) < 1000


class _Plain:
    def __init__(self) -> None:
        self.got: list[ChatMessage] = []

    async def chat(self, messages, **kwargs) -> str:
        self.got = messages
        return "ok"


def test_the_client_trims_what_it_sends() -> None:
    inner = _Plain()
    client = FittedClient(inner, 4096)
    assert not hasattr(client, "chat_stream")
    asyncio.run(client.chat(_chat(_tool("z" * 40000))))
    assert _size(inner.got) < 13000
    assert fitted(inner, 0) is inner
