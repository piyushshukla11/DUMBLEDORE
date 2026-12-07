from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from pydantic import BaseModel

from dumbledore.llm import (
    ChatMessage,
    LLMClient,
    LLMConnectionError,
    LLMError,
    LLMResponseError,
    LLMTimeoutError,
)


class AnswerModel(BaseModel):
    answer: str
    confidence: float


def test_chat_plain_text() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": "Use ls -la."}}
                ]
            },
        )

    transport = httpx.MockTransport(handler)

    async def run() -> str:
        async with LLMClient(
            base_url="http://localhost:11434/v1/",
            model="qwen2.5:7b",
            transport=transport,
        ) as client:
            return await client.chat([ChatMessage(role="user", content="list files")])

    result = asyncio.run(run())
    assert result == "Use ls -la."
    assert captured["method"] == "POST"
    assert captured["url"] == "http://localhost:11434/v1/chat/completions"
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["model"] == "qwen2.5:7b"
    assert body["stream"] is False
    assert "response_format" not in body


def test_chat_json_schema_pydantic_and_structured() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '{"answer": "ok", "confidence": 0.9}',
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)

    async def run() -> AnswerModel:
        client = LLMClient(
            base_url="http://localhost:11434/v1",
            model="qwen2.5:7b",
            transport=transport,
        )
        return await client.chat_structured(
            [{"role": "user", "content": "status?"}],
            AnswerModel,
        )

    parsed = asyncio.run(run())
    assert parsed == AnswerModel(answer="ok", confidence=0.9)
    body = captured["body"]
    assert isinstance(body, dict)
    fmt = body["response_format"]
    assert fmt["type"] == "json_schema"
    assert fmt["json_schema"]["name"] == "AnswerModel"
    assert fmt["json_schema"]["strict"] is True
    assert "properties" in fmt["json_schema"]["schema"]


def test_chat_json_schema_raw_dict() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"cmd": "pwd"}'}}]},
        )

    schema = {
        "type": "object",
        "properties": {"cmd": {"type": "string"}},
        "required": ["cmd"],
    }
    client = LLMClient(
        base_url="http://localhost:11434/v1",
        model="qwen2.5:7b",
        transport=httpx.MockTransport(handler),
    )
    out = asyncio.run(
        client.chat(
            [{"role": "user", "content": "cwd?"}],
            response_schema=schema,
            schema_name="CommandReply",
        )
    )
    assert out == '{"cmd": "pwd"}'
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "CommandReply",
            "strict": True,
            "schema": schema,
        },
    }


def test_chat_structured_invalid_json_raises_response_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "not json"}}]},
        )

    client = LLMClient(
        base_url="http://localhost:11434/v1",
        model="qwen2.5:7b",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(LLMResponseError):
        asyncio.run(
            client.chat_structured([{"role": "user", "content": "hi"}], AnswerModel)
        )


def test_connection_error_is_typed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = LLMClient(
        base_url="http://localhost:11434/v1",
        model="qwen2.5:7b",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(LLMConnectionError):
        asyncio.run(client.chat([{"role": "user", "content": "hi"}]))


def test_timeout_error_is_typed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("read timed out", request=request)

    client = LLMClient(
        base_url="http://localhost:11434/v1",
        model="qwen2.5:7b",
        timeout=1.5,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(LLMTimeoutError):
        asyncio.run(client.chat([{"role": "user", "content": "hi"}]))


def test_http_error_and_malformed_response() -> None:
    def error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="server error")

    client = LLMClient(
        base_url="http://localhost:11434/v1",
        model="qwen2.5:7b",
        transport=httpx.MockTransport(error_handler),
    )
    with pytest.raises(LLMResponseError) as exc_info:
        asyncio.run(client.chat([{"role": "user", "content": "hi"}]))
    assert exc_info.value.status_code == 500

    def bad_payload_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []})

    client_bad = LLMClient(
        base_url="http://localhost:11434/v1",
        model="qwen2.5:7b",
        transport=httpx.MockTransport(bad_payload_handler),
    )
    with pytest.raises(LLMResponseError):
        asyncio.run(client_bad.chat([{"role": "user", "content": "hi"}]))


def test_list_models() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert str(request.url) == "http://localhost:11434/v1/models"
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"id": "qwen2.5:7b"}, {"id": "llama3.2:latest"}],
            },
        )

    client = LLMClient(
        base_url="http://localhost:11434/v1",
        model="qwen2.5:7b",
        transport=httpx.MockTransport(handler),
    )
    models = asyncio.run(client.list_models())
    assert models == ["qwen2.5:7b", "llama3.2:latest"]


def _pull_client(handler) -> LLMClient:
    return LLMClient(
        "http://localhost:11434/v1", "m", transport=httpx.MockTransport(handler)
    )


def _collect(client: LLMClient, name: str) -> list[dict]:
    async def go() -> list[dict]:
        return [m async for m in client.pull_model(name)]

    return asyncio.run(go())


def test_pull_streams_progress_from_the_native_api() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        lines = [
            {"status": "pulling manifest"},
            {"status": "downloading", "total": 100, "completed": 40},
            {"status": "success"},
        ]
        return httpx.Response(
            200, content="\n".join(json.dumps(x) for x in lines) + "\n"
        )

    messages = _collect(_pull_client(handler), "qwen2.5:7b")
    assert seen["url"] == "http://localhost:11434/api/pull"  # not under /v1
    assert seen["body"]["model"] == "qwen2.5:7b"
    assert [m["status"] for m in messages] == [
        "pulling manifest",
        "downloading",
        "success",
    ]


def test_pull_rejects_bad_names_before_any_request() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200)

    for bad in ["", "-x", "a b", "x;rm -rf /", "../etc", "a\nb"]:
        with pytest.raises(LLMError):
            _collect(_pull_client(handler), bad)
    assert calls == []


def test_pull_reports_errors() -> None:
    def http_error(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="model not found")

    with pytest.raises(LLMResponseError, match="404"):
        _collect(_pull_client(http_error), "nope")

    def stream_error(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content='{"error": "pull failed: no space"}\n')

    with pytest.raises(LLMResponseError, match="no space"):
        _collect(_pull_client(stream_error), "big")

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMConnectionError):
        _collect(_pull_client(down), "m")


def test_warm_up_loads_the_model_with_ollamas_own_keep_alive() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"done": True})

    client = LLMClient(
        "http://localhost:11434/v1", "m", transport=httpx.MockTransport(handler)
    )
    assert asyncio.run(client.warm_up(30)) is True
    assert seen["url"] == "http://localhost:11434/api/chat"
    assert seen["body"] == {
        "model": "m",
        "messages": [],
        "stream": False,
        "keep_alive": "30m",
    }


def test_warm_up_never_raises_and_never_leaves_this_machine() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    local = LLMClient(
        "http://localhost:11434/v1", "m", transport=httpx.MockTransport(down)
    )
    assert asyncio.run(local.warm_up()) is False

    def never(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("must not be called")

    remote = LLMClient(
        "https://api.example.com/v1", "m", transport=httpx.MockTransport(never)
    )
    assert asyncio.run(remote.warm_up()) is False
