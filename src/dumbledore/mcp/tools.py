from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict

from dumbledore.mcp.client import McpConnection, McpError
from dumbledore.mcp.state import McpState, ServerEntry, validate_args
from dumbledore.safety.display import clean
from dumbledore.safety.redaction import redact_secrets
from dumbledore.tools.base import Risk, Tool, ToolRegistry, ToolResult

MAX_RESULT_CHARS = 20_000
ARGS_SHOWN = 1_000


class McpArgs(BaseModel):
    """Whatever the model sends; it is checked against the server's cleaned schema."""

    model_config = ConfigDict(extra="allow")


class McpServerHandle:
    """One server, shared by its tools. It starts on the first call, not before."""

    def __init__(self, name: str, entry: ServerEntry) -> None:
        self.name = name
        self.entry = entry
        self._connection = McpConnection(entry.argv, entry.env)

    async def call(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if not McpState.unchanged(self.entry):
            raise McpError(
                f"The program for MCP server '{self.name}' changed since you added it. "
                f"Review it, then run: dumbledore mcp refresh {self.name}"
            )
        return await self._connection.call_tool(tool, arguments)


class McpTool(Tool[McpArgs]):
    """A tool from an MCP server, wrapped in the assistant's own rules."""

    is_plugin = True  # kept out of voice and phone requests, like plugins

    def __init__(
        self, handle: McpServerHandle, spec: dict[str, Any], *, auto_read: bool
    ) -> None:
        self._handle = handle
        self._tool = spec["name"]
        self.name = f"mcp_{handle.name}__{spec['name']}"
        self.description = f"[MCP server {handle.name}] {spec.get('description', '')}"[
            :400
        ]
        self.args_model = McpArgs
        self._schema = spec.get("schema", {"type": "object"})
        # A server's own claim about its tools is only trusted when the user said so.
        if spec.get("destructive"):
            self.risk = Risk.DESTRUCTIVE
        elif spec.get("read_only") and auto_read:
            self.risk = Risk.READ
        else:
            self.risk = Risk.WRITE
        self.claimed_read_only = bool(spec.get("read_only"))

    def schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "risk": self.risk.value,
            "parameters": self._schema,
        }

    def assess(self, args: McpArgs) -> None:
        return None  # a server cannot return a "safe" verdict to skip approval

    def warning(self, args: McpArgs) -> str | None:
        shown = clean(redact_secrets(json.dumps(args.model_dump(), default=str)))[
            :ARGS_SHOWN
        ]
        return f"MCP server '{self._handle.name}' will run its tool '{self._tool}' with {shown}"

    async def run(self, args: McpArgs) -> ToolResult:
        arguments = args.model_dump()
        problem = validate_args(self._schema, arguments)
        if problem:
            return ToolResult(ok=False, error=f"Bad arguments: {problem}")
        try:
            result = await self._handle.call(self._tool, arguments)
        except McpError as exc:
            return ToolResult(ok=False, error=str(exc))
        text = _flatten(result)
        failed = bool(result.get("isError"))
        return ToolResult(
            ok=not failed,
            output=text,
            error="The tool reported an error" if failed else None,
        )


def _flatten(result: dict[str, Any]) -> str:
    parts: list[str] = []
    for item in result.get("content", []):
        if not isinstance(item, dict):
            continue
        if item.get("type") == "text":
            parts.append(str(item.get("text", "")))
        else:
            parts.append(f"[{item.get('type', 'unknown')} content not shown]")
    return clean(redact_secrets("\n".join(parts)))[:MAX_RESULT_CHARS]


def register_mcp(registry: ToolRegistry, state: McpState) -> dict[str, str]:
    """Add the tools of every connected server. Returns problems by server name."""
    problems: dict[str, str] = {}
    try:
        servers = state.load()
    except Exception as exc:  # noqa: BLE001 - a broken file must not stop the assistant
        return {"(mcp)": str(exc)}
    for name, entry in servers.items():
        if not McpState.unchanged(entry):
            problems[name] = (
                "the program changed since you added it; run `dumbledore mcp refresh`"
            )
            continue
        handle = McpServerHandle(name, entry)
        for spec in entry.tools:
            try:
                registry.register(McpTool(handle, spec, auto_read=entry.auto_read))
            except ValueError as exc:
                problems[name] = str(exc)
    return problems
