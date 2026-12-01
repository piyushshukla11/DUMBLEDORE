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
