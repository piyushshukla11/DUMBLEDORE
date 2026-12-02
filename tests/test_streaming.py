from __future__ import annotations

import asyncio
import json
import random

import httpx
import pytest
from typer.testing import CliRunner

from dumbledore.agent.loop import run_agent
from dumbledore.agent.stream import AnswerStreamer
from dumbledore.cli import app
from dumbledore.llm import LLMClient, LLMConnectionError
from dumbledore.tools.base import ToolRegistry

ANSWERS = [
    "hello world",
    'quotes " and \\ backslash / slash',
    "line one\nline two\ttabbed",
    "café ☃ 日本語 😀 done",
    "\x1b[31mred\x07",
]


def _split(text: str, rng: random.Random) -> list[str]:
    cuts = sorted(
        rng.sample(range(1, len(text)), min(len(text) - 1, rng.randint(0, 8)))
    )
    return [text[a:b] for a, b in zip([0, *cuts], [*cuts, len(text)], strict=True)]


@pytest.mark.parametrize("answer", ANSWERS)
@pytest.mark.parametrize("ascii_only", [True, False])
def test_the_answer_comes_out_whole_however_the_reply_is_cut(
    answer: str, ascii_only: bool
) -> None:
    raw = json.dumps({"answer": answer}, ensure_ascii=ascii_only)
    rng = random.Random(7)
    for _ in range(200):
        streamer = AnswerStreamer()
        shown = "".join(streamer.feed(piece) for piece in _split(raw, rng))
        assert shown == answer
        assert streamer.finished


@pytest.mark.parametrize(
    "raw",
    [
        '{"tool": "read_file", "args": {"path": "a"}}',
        '{"plan": ["one", "two"]}',
        '{"answer_not": "x"}',
        "not json at all, just talking",
    ],
)
def test_only_answers_are_ever_shown(raw: str) -> None:
    streamer = AnswerStreamer()
    assert "".join(streamer.feed(raw[i : i + 3]) for i in range(0, len(raw), 3)) == ""


def test_a_cut_off_answer_is_not_marked_finished() -> None:
    streamer = AnswerStreamer()
    assert streamer.feed('{"answer": "half an ans') == "half an ans"
    assert not streamer.finished


def _sse(*pieces: str) -> bytes:
    lines = [
        "data: " + json.dumps({"choices": [{"delta": {"content": piece}}]})
        for piece in pieces
    ]
    lines.append("data: [DONE]")
    return ("\n\n".join(lines) + "\n\n").encode()


def _client(handler) -> LLMClient:
    return LLMClient(
        base_url="http://localhost:1/v1",
        model="m",
        transport=httpx.MockTransport(handler),
    )


def _stream_response(*pieces: str) -> httpx.Response:
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=_sse(*pieces)
    )


def test_chat_stream_yields_the_pieces_and_sends_stream_true() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return _stream_response("Hel", "lo", "")

    async def go() -> list[str]:
        async with _client(handler) as client:
            return [
                p async for p in client.chat_stream([{"role": "user", "content": "x"}])
            ]

    assert asyncio.run(go()) == ["Hel", "lo"]
    assert seen["stream"] is True


def test_chat_stream_falls_back_when_the_server_ignores_stream() -> None:
    body = {"choices": [{"message": {"content": "whole reply"}}]}

    async def go() -> list[str]:
        async with _client(lambda r: httpx.Response(200, json=body)) as client:
            return [
                p async for p in client.chat_stream([{"role": "user", "content": "x"}])
            ]

    assert asyncio.run(go()) == ["whole reply"]


def test_chat_stream_reports_errors() -> None:
    async def go() -> None:
        def boom(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("down")

        async with _client(boom) as client:
            async for _ in client.chat_stream([{"role": "user", "content": "x"}]):
                pass

    with pytest.raises(LLMConnectionError):
        asyncio.run(go())


def test_the_agent_loop_streams_an_answer_and_marks_it_streamed() -> None:
    reply = json.dumps({"answer": "streamed text"})
    pieces = [reply[i : i + 4] for i in range(0, len(reply), 4)]
    shown: list[str] = []

    async def go():
        async with _client(lambda r: _stream_response(*pieces)) as client:
            return await run_agent(
                "hi", llm=client, registry=ToolRegistry(), on_token=shown.append
            )

    result = asyncio.run(go())
    assert result.ok and result.answer == "streamed text"
    assert result.streamed is True
    assert "".join(shown) == "streamed text"


def test_without_a_callback_nothing_streams() -> None:
    async def go():
        body = {"choices": [{"message": {"content": json.dumps({"answer": "x"})}}]}
        async with _client(lambda r: httpx.Response(200, json=body)) as client:
            return await run_agent("hi", llm=client, registry=ToolRegistry())

    assert asyncio.run(go()).streamed is False


def test_ask_prints_the_streamed_answer_once_and_cleans_control_codes(
    monkeypatch, tmp_path
) -> None:
    reply = json.dumps({"answer": "hello \x1b[31mred\x1b[0m world"})
    monkeypatch.setenv("DUMBLEDORE_CONFIG_FILE", str(tmp_path / "none.toml"))
    monkeypatch.setenv("DUMBLEDORE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(
        "dumbledore.cli._make_client",
        lambda settings: _client(
            lambda r: _stream_response(
                *[reply[i : i + 5] for i in range(0, len(reply), 5)]
            )
        ),
    )
    out = CliRunner().invoke(app, ["ask", "hi"])
    assert out.exit_code == 0, out.output
    assert out.stdout.count("hello") == 1
    assert "\x1b" not in out.stdout
    assert "\\x1b" in out.stdout
