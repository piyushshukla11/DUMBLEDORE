from __future__ import annotations

import base64
import json
import re
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any, Self, TypeVar
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel

from dumbledore.llm_errors import (
    LLMConnectionError,
    LLMError,
    LLMResponseError,
    LLMTimeoutError,
)
from dumbledore.llm_types import ChatMessage

_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,100}$")

T = TypeVar("T", bound=BaseModel)


_DONE = object()


def _sse_piece(line: str) -> str | object | None:
    """One server-sent line -> the text it carries, `_DONE`, or None to skip it."""
    line = line.strip()
    if not line.startswith("data:"):
        return None
    body = line[5:].strip()
    if body == "[DONE]":
        return _DONE
    try:
        data = json.loads(body)
        choice = data["choices"][0]
        if choice.get("error"):
            raise LLMResponseError(str(choice["error"]))
        text = (choice.get("delta") or {}).get("content")
    except LLMResponseError:
        raise
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return None
    return text if isinstance(text, str) else None


def is_local_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {"localhost", "::1"} or host.startswith("127.")


def _build_response_format(
    response_schema: type[BaseModel] | dict[str, Any],
    schema_name: str | None = None,
) -> dict[str, Any]:
    if isinstance(response_schema, type) and issubclass(response_schema, BaseModel):
        return {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name or response_schema.__name__,
                "strict": True,
                "schema": response_schema.model_json_schema(),
            },
        }

    if (
        response_schema.get("type") == "json_schema"
        and "json_schema" in response_schema
    ):
        return response_schema

    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema_name or "response",
            "strict": True,
            "schema": response_schema,
        },
    }


class LLMClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        timeout: float = 60.0,
        temperature: float | None = None,
        max_tokens: int | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        # Defaults for every request. A low temperature keeps tool calls steady, and a reply
        # cap stops a model that never closes a string from running until the timeout.
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.model = model
        self.timeout = timeout
        self._transport = transport
        self._client = client
        self._owns_client = client is None

    def _create_httpx_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout,
            transport=self._transport,
        )

    async def __aenter__(self) -> Self:
        if self._client is None:
            self._client = self._create_httpx_client()
            self._owns_client = True
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    @asynccontextmanager
    async def _session(self):
        if self._client is not None:
            yield self._client
            return
        async with self._create_httpx_client() as client:
            yield client

    async def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            async with self._session() as client:
                response = await client.request(method, path, **kwargs)
                response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                f"Request to {self.base_url}{path} timed out after {self.timeout}s"
            ) from exc
        except httpx.ConnectError as exc:
            raise LLMConnectionError(
                f"Could not connect to {self.base_url}: {exc}"
            ) from exc
        except httpx.TransportError as exc:
            # Other transport failures (e.g. broken pipe, protocol errors) belong here too.
            raise LLMConnectionError(
                f"Transport error talking to {self.base_url}: {exc}"
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text.strip()
            raise LLMResponseError(
                f"HTTP {exc.response.status_code} from {self.base_url}{path}: {detail}",
                status_code=exc.response.status_code,
            ) from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMResponseError(f"Invalid JSON from {self.base_url}{path}") from exc

        if not isinstance(data, dict):
            raise LLMResponseError(f"Expected JSON object from {self.base_url}{path}")
        return data

    async def pull_model(self, name: str) -> AsyncIterator[dict[str, Any]]:
        """Ask Ollama to download a model, yielding its progress messages."""
        if not _MODEL_NAME_RE.match(name):
            raise LLMError(f"Not a valid model name: {name!r}")
        root = self.base_url.removesuffix("/v1")
        try:
            async with (
                httpx.AsyncClient(
                    base_url=root,
                    timeout=httpx.Timeout(self.timeout, read=None),
                    transport=self._transport,
                ) as client,
                client.stream(
                    "POST", "/api/pull", json={"model": name, "stream": True}
                ) as response,
            ):
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", errors="replace")
                    raise LLMResponseError(
                        f"HTTP {response.status_code} from {root}/api/pull: {body.strip()}",
                        status_code=response.status_code,
                    )
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        message = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(message, dict):
                        if message.get("error"):
                            raise LLMResponseError(str(message["error"]))
                        yield message
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"Pull of {name} timed out") from exc
        except httpx.TransportError as exc:
            raise LLMConnectionError(f"Could not connect to {root}: {exc}") from exc

    async def warm_up(self, keep_minutes: float = 30.0) -> bool:
        """Ask Ollama to load the model now and keep it loaded. Never raises.

        An empty chat request loads a model without generating anything. The
        OpenAI-style path cannot ask for a keep-alive time, so this uses Ollama's own.
        """
        if not is_local_url(self.base_url):
            return False
        root = self.base_url.removesuffix("/v1")
        payload = {
            "model": self.model,
            "messages": [],
            "stream": False,
            "keep_alive": f"{max(1, round(keep_minutes))}m",
        }
        try:
            async with httpx.AsyncClient(
                base_url=root, timeout=self.timeout, transport=self._transport
            ) as client:
                response = await client.post("/api/chat", json=payload)
        except httpx.HTTPError:
            return False
        return response.status_code < 400

    async def list_models(self) -> list[str]:
        data = await self._request("GET", "/models")
        items = data.get("data")
        if not isinstance(items, list):
            raise LLMResponseError("Malformed /models response: missing 'data' list")
        return [
            item["id"]
            for item in items
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        ]

    async def chat(
        self,
        messages: Sequence[ChatMessage | dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        response_schema: type[BaseModel] | dict[str, Any] | None = None,
        schema_name: str | None = None,
    ) -> str:
        serialized_messages = [
            msg.model_dump() if isinstance(msg, ChatMessage) else dict(msg)
            for msg in messages
        ]
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": serialized_messages,
            "stream": False,
        }
        if temperature is None:
            temperature = self.temperature
        if temperature is not None:
            payload["temperature"] = temperature
        if self.max_tokens:
            payload["max_tokens"] = self.max_tokens
        if response_schema is not None:
            payload["response_format"] = _build_response_format(
                response_schema, schema_name
            )

        data = await self._request("POST", "/chat/completions", json=payload)
        return self._extract_content(data)

    async def chat_stream(
        self,
        messages: Sequence[ChatMessage | dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        response_schema: type[BaseModel] | dict[str, Any] | None = None,
        schema_name: str | None = None,
    ) -> AsyncIterator[str]:
        """Like `chat`, but yields the reply in pieces as the model writes it."""
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": [
                msg.model_dump() if isinstance(msg, ChatMessage) else dict(msg)
                for msg in messages
            ],
            "stream": True,
        }
        if temperature is None:
            temperature = self.temperature
        if temperature is not None:
            payload["temperature"] = temperature
        if self.max_tokens:
            payload["max_tokens"] = self.max_tokens
        if response_schema is not None:
            payload["response_format"] = _build_response_format(
                response_schema, schema_name
            )
        try:
            async with (
                self._session() as client,
                client.stream("POST", "/chat/completions", json=payload) as response,
            ):
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", "replace")
                    raise LLMResponseError(
                        f"HTTP {response.status_code} from {self.base_url}"
                        f"/chat/completions: {body.strip()}",
                        status_code=response.status_code,
                    )
                kind = response.headers.get("content-type", "")
                if "text/event-stream" not in kind:
                    # The server ignored stream=true: treat it as one whole reply.
                    try:
                        whole = json.loads((await response.aread()).decode())
                    except ValueError as exc:
                        raise LLMResponseError(
                            f"Invalid JSON from {self.base_url}/chat/completions"
                        ) from exc
                    yield self._extract_content(whole)
                    return
                async for line in response.aiter_lines():
                    piece = _sse_piece(line)
                    if piece is _DONE:
                        return
                    if piece:
                        yield piece
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                f"Streaming from {self.base_url} timed out after {self.timeout}s"
            ) from exc
        except httpx.TransportError as exc:
            raise LLMConnectionError(
                f"Could not stream from {self.base_url}: {exc}"
            ) from exc

    @staticmethod
    def _extract_content(data: dict[str, Any]) -> str:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMResponseError(
                "Malformed /chat/completions response: missing choices"
            )

        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise LLMResponseError(
                "Malformed /chat/completions response: missing message content"
            )
        return content

    async def chat_with_image(
        self,
        prompt: str,
        image_png: bytes,
        *,
        system: str | None = None,
        model: str | None = None,
    ) -> str:
        """Ask a vision model about one PNG. Only ever sent to a local server."""
        if not is_local_url(self.base_url):
            raise LLMError(
                "Refusing to send a screenshot to a non-local server "
                f"({self.base_url}). Screenshots stay on this machine."
            )
        encoded = base64.b64encode(image_png).decode("ascii")
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{encoded}"},
                    },
                ],
            }
        )
        payload = {"model": model or self.model, "messages": messages, "stream": False}
        data = await self._request("POST", "/chat/completions", json=payload)
        return self._extract_content(data)

    async def chat_structured(
        self,
        messages: Sequence[ChatMessage | dict[str, str]],
        response_model: type[T],
        *,
        model: str | None = None,
        temperature: float | None = None,
    ) -> T:
        raw = await self.chat(
            messages,
            model=model,
            temperature=temperature,
            response_schema=response_model,
        )
        try:
            return response_model.model_validate_json(raw)
        except Exception as exc:
            raise LLMResponseError(
                f"Response did not match {response_model.__name__}: {exc}"
            ) from exc
