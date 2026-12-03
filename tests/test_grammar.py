from __future__ import annotations

import asyncio
import json
from pathlib import Path

from pydantic import BaseModel

from dumbledore.agent.grammar import build_step_schema, schema_size
from dumbledore.agent.loop import STEP_JSON_SCHEMA, run_agent
from dumbledore.assembly import build_registry
from dumbledore.config import Settings
from dumbledore.llm_errors import LLMResponseError
from dumbledore.tools.base import Risk, Tool, ToolRegistry, ToolResult


def _registry(tmp_path: Path) -> ToolRegistry:
    registry, _ = build_registry(Settings(data_dir=tmp_path), None)
    return registry


def _variants(schema: dict) -> dict[str, dict]:
    out = {}
    for variant in schema["anyOf"]:
        props = variant["properties"]
        key = props["tool"]["const"] if "tool" in props else next(iter(props))
        out[key] = variant
    return out


def test_every_real_tool_is_listed_by_name_and_nothing_else(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    variants = _variants(build_step_schema(registry))
    tool_names = {t["name"] for t in registry.schemas()}
    assert tool_names <= set(variants)
    assert set(variants) - tool_names == {"answer", "plan"}
    assert all(v["additionalProperties"] is False for v in variants.values())


def test_each_tool_gets_its_own_argument_shape(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    variants = _variants(build_step_schema(registry))
    for tool in registry.schemas():
        args = variants[tool["name"]]["properties"]["args"]
        wanted = set(tool["parameters"].get("properties", {}))
        assert set(args.get("properties", {})) == wanted, tool["name"]
        if wanted:
            assert args["additionalProperties"] is False


def test_nested_definitions_are_hoisted_and_every_reference_resolves(
    tmp_path: Path,
) -> None:
    schema = build_step_schema(_registry(tmp_path))
    text = json.dumps(schema)
    assert "$defs" in schema
    for ref in {part.split('"')[0] for part in text.split('"$ref": "')[1:]}:
        assert (
            ref.startswith("#/$defs/")
            and ref.removeprefix("#/$defs/") in schema["$defs"]
        )


def test_validation_only_keywords_stay_out_of_the_grammar(tmp_path: Path) -> None:
    text = json.dumps(build_step_schema(_registry(tmp_path)))
    for word in ("minLength", "exclusiveMinimum", "maximum", '"title"', '"default"'):
        assert word not in text
    assert schema_size(build_step_schema(_registry(tmp_path))) < 12000


def test_escalate_is_only_in_the_schema_when_allowed(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    assert "escalate" not in _variants(build_step_schema(registry))
    assert "escalate" in _variants(build_step_schema(registry, can_escalate=True))


class _Odd(BaseModel):
    value: str


class _OddTool(Tool):
    name = "odd"
    description = "uses a keyword a grammar converter may not support"
    risk = Risk.READ
    args_model = _Odd

    def schema(self) -> dict:
        data = super().schema()
        data["parameters"]["not"] = {"const": "x"}
        return data

    async def run(self, args: _Odd) -> ToolResult:
        return ToolResult(ok=True, output="x")


def test_a_tool_with_an_unsupported_keyword_gets_loose_arguments_but_keeps_its_name() -> (
    None
):
    registry = ToolRegistry()
    registry.register(_OddTool())
    variant = _variants(build_step_schema(registry))["odd"]
    assert variant["properties"]["args"] == {"type": "object"}


class _Server:
    """Rejects the strict schema once, like a server that cannot build the grammar."""

    def __init__(self, reject: bool) -> None:
        self.reject = reject
        self.schemas: list = []

    async def chat(self, messages, *, response_schema=None, schema_name=None) -> str:
        self.schemas.append(response_schema)
        if self.reject and response_schema is not STEP_JSON_SCHEMA:
            raise LLMResponseError("grammar failed", status_code=400)
        return json.dumps({"answer": "done"})


def test_the_strict_schema_is_sent_when_constraining(tmp_path: Path) -> None:
    server = _Server(reject=False)
    result = asyncio.run(
        run_agent("hi", llm=server, registry=_registry(tmp_path), constrain=True)
    )
    assert result.ok
    assert server.schemas[0] is not STEP_JSON_SCHEMA and "anyOf" in server.schemas[0]


def test_a_server_that_rejects_the_strict_schema_falls_back_to_the_plain_one(
    tmp_path: Path,
) -> None:
    server = _Server(reject=True)
    result = asyncio.run(
        run_agent("hi", llm=server, registry=_registry(tmp_path), constrain=True)
    )
    assert result.ok and result.answer == "done"
    assert server.schemas[-1] is STEP_JSON_SCHEMA


def test_other_errors_are_not_swallowed(tmp_path: Path) -> None:
    class Broken:
        async def chat(self, *a, **k) -> str:
            raise LLMResponseError("server error", status_code=500)

    try:
        asyncio.run(
            run_agent("hi", llm=Broken(), registry=_registry(tmp_path), constrain=True)
        )
    except LLMResponseError as exc:
        assert exc.status_code == 500
    else:
        raise AssertionError("expected the error to surface")


def test_constraining_is_on_by_default_and_can_be_turned_off(
    monkeypatch, tmp_path
) -> None:
    from dumbledore import cli

    monkeypatch.setenv("DUMBLEDORE_CONFIG_FILE", str(tmp_path / "none.toml"))
    assert cli.load_settings().constrain_tools is True
    monkeypatch.setenv("DUMBLEDORE_CONSTRAIN_TOOLS", "false")
    assert cli.load_settings().constrain_tools is False


def test_default_temperature_and_reply_cap_are_sent_and_can_be_overridden() -> None:
    import httpx

    from dumbledore.llm import LLMClient

    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        body = {"choices": [{"message": {"content": "hi"}}]}
        return httpx.Response(200, json=body)

    async def go() -> None:
        async with LLMClient(
            "http://localhost:1/v1",
            "m",
            temperature=0.2,
            max_tokens=100,
            transport=httpx.MockTransport(handler),
        ) as client:
            await client.chat([{"role": "user", "content": "x"}])
            await client.chat([{"role": "user", "content": "x"}], temperature=0.9)

    asyncio.run(go())
    assert seen[0]["temperature"] == 0.2 and seen[0]["max_tokens"] == 100
    assert seen[1]["temperature"] == 0.9


def test_a_plain_client_sends_neither_so_other_callers_are_unchanged() -> None:
    import httpx

    from dumbledore.llm import LLMClient

    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    async def go() -> None:
        async with LLMClient(
            "http://localhost:1/v1", "m", transport=httpx.MockTransport(handler)
        ) as client:
            await client.chat([{"role": "user", "content": "x"}])

    asyncio.run(go())
    assert "temperature" not in seen[0] and "max_tokens" not in seen[0]


def test_settings_have_a_low_default_temperature(monkeypatch, tmp_path) -> None:
    from dumbledore import cli

    monkeypatch.setenv("DUMBLEDORE_CONFIG_FILE", str(tmp_path / "none.toml"))
    assert cli.load_settings().temperature == 0.2
    monkeypatch.setenv("DUMBLEDORE_TEMPERATURE", "0")
    assert cli.load_settings().temperature == 0
