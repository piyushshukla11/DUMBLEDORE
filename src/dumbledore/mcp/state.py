from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dumbledore.safety.display import clean
from dumbledore.safety.redaction import redact_secrets

SERVER_NAME_RE = re.compile(r"^[a-z][a-z0-9]{0,19}$")
TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,48}$")
ENV_NAME_RE = re.compile(r"^[A-Z_][A-Z0-9_]{0,63}$")
MAX_TOOLS = 40
MAX_SCHEMA_BYTES = 4_000
MAX_DEPTH = 4
MAX_PROPERTIES = 30
STATE_FILE = "mcp.json"
_KEPT = {"type", "properties", "required", "enum", "items", "default", "additionalProperties", "format",
         "minimum", "maximum", "minLength", "maxLength", "description", "title"}  # fmt: skip


class McpStateError(Exception):
    pass


def check_server_name(name: str) -> str:
    if not SERVER_NAME_RE.match(name):
        raise McpStateError(
            "A server name is lowercase letters and digits, starting with a letter, up to 20 long"
        )
    return name


def text_of(value: Any, limit: int) -> str:
    return clean(redact_secrets(str(value)))[:limit]


def sanitize_schema(schema: Any, depth: int = 0) -> dict[str, Any]:
    """Keep the parts of a tool's input schema that describe its arguments. A server's
    text is untrusted, so descriptions are short and cleaned and unknown keys are dropped."""
    if not isinstance(schema, dict) or depth > MAX_DEPTH:
        return {}
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key not in _KEPT:
            continue
        if key == "properties" and isinstance(value, dict):
            out[key] = {
                str(name)[:48]: sanitize_schema(sub, depth + 1)
                for name, sub in list(value.items())[:MAX_PROPERTIES]
            }
        elif key == "items":
            out[key] = sanitize_schema(value, depth + 1)
        elif key in {"description", "title"}:
            out[key] = text_of(value, 100)
        elif key == "required" and isinstance(value, list):
            out[key] = [str(v)[:48] for v in value[:MAX_PROPERTIES]]
        elif key == "enum" and isinstance(value, list):
            out[key] = [
                v for v in value[:30] if isinstance(v, str | int | float | bool)
            ]
        elif key in {"type", "format"} and isinstance(value, str | list):
            out[key] = value if isinstance(value, str) else [str(v) for v in value[:4]]
        elif (
            key == "additionalProperties"
            and isinstance(value, bool)
            or isinstance(value, str | int | float | bool)
            or value is None
        ):
            out[key] = value
    return out


def sanitize_tool(raw: dict[str, Any]) -> dict[str, Any] | None:
    name = raw.get("name")
    if not isinstance(name, str) or not TOOL_NAME_RE.match(name):
        return None
    schema = sanitize_schema(raw.get("inputSchema"))
    schema.setdefault("type", "object")
    if len(json.dumps(schema)) > MAX_SCHEMA_BYTES:
        return None
    annotations = (
        raw.get("annotations") if isinstance(raw.get("annotations"), dict) else {}
    )
    return {
        "name": name,
        "description": text_of(raw.get("description", ""), 300),
        "schema": schema,
        "read_only": annotations.get("readOnlyHint") is True,
        "destructive": annotations.get("destructiveHint") is True,
    }


def sanitize_tools(raw_tools: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Returns (usable tools, how many were dropped as malformed, duplicate or too many)."""
    kept: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in raw_tools:
        tool = sanitize_tool(raw)
        if tool is None or tool["name"] in seen or len(kept) >= MAX_TOOLS:
            continue
        seen.add(tool["name"])
        kept.append(tool)
    return kept, len(raw_tools) - len(kept)


def validate_args(
    schema: dict[str, Any], args: Any, path: str = "arguments", depth: int = 0
) -> str | None:
    """A small check of the model's arguments against the (cleaned) schema."""
    kind = schema.get("type")
    kinds = {kind} if isinstance(kind, str) else set(kind or [])
    if kinds:
        checks = {
            "object": isinstance(args, dict),
            "array": isinstance(args, list),
            "string": isinstance(args, str),
            "integer": isinstance(args, int) and not isinstance(args, bool),
            "number": isinstance(args, int | float) and not isinstance(args, bool),
            "boolean": isinstance(args, bool),
            "null": args is None,
        }
        if not any(checks.get(k, True) for k in kinds):
            return f"{path} should be {' or '.join(sorted(kinds))}"
    if "enum" in schema and args not in schema["enum"]:
        return f"{path} must be one of {schema['enum'][:8]}"
    if isinstance(args, dict) and depth <= MAX_DEPTH:
        props = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in args:
                return f"{path}.{name} is required"
        if schema.get("additionalProperties") is False:
            extra = sorted(set(args) - set(props))
            if extra:
                return f"{path}.{extra[0]} is not allowed"
        for name, value in args.items():
            if name in props:
                problem = validate_args(props[name], value, f"{path}.{name}", depth + 1)
                if problem:
                    return problem
    if isinstance(args, list) and "items" in schema and depth <= MAX_DEPTH:
        for index, value in enumerate(args[:50]):
            problem = validate_args(
                schema["items"], value, f"{path}[{index}]", depth + 1
            )
            if problem:
                return problem
    return None


@dataclass
class ServerEntry:
    argv: list[str]
    exe: str
    exe_sha256: str
    env: dict[str, str] = field(default_factory=dict)
    auto_read: bool = False
    tools: list[dict[str, Any]] = field(default_factory=list)


def resolve_executable(command: str) -> Path:
    found = shutil.which(command)
    if found is None:
        raise McpStateError(f"No program called {command!r} was found")
    return Path(found).resolve()


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


class McpState:
    """The servers the user chose to connect, pinned to the program's file hash."""

    def __init__(self, data_dir: Path) -> None:
        self.path = Path(data_dir) / STATE_FILE

    def load(self) -> dict[str, ServerEntry]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except ValueError as exc:
            raise McpStateError(f"{self.path} is corrupt: {exc}") from exc
        servers: dict[str, ServerEntry] = {}
        for name, item in raw.get("servers", {}).items():
            if not SERVER_NAME_RE.match(name) or not isinstance(item, dict):
                continue
            env = {
                k: str(v)
                for k, v in (item.get("env") or {}).items()
                if ENV_NAME_RE.match(k)
            }
            servers[name] = ServerEntry(
                argv=[str(a) for a in item.get("argv", [])],
                exe=str(item.get("exe", "")),
                exe_sha256=str(item.get("exe_sha256", "")),
                env=env,
                auto_read=bool(item.get("auto_read", False)),
                tools=[t for t in item.get("tools", []) if isinstance(t, dict)],
            )
        return servers

    def _save(self, servers: dict[str, ServerEntry]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        data = {
            "servers": {
                n: {
                    "argv": e.argv,
                    "exe": e.exe,
                    "exe_sha256": e.exe_sha256,
                    "env": e.env,
                    "auto_read": e.auto_read,
                    "tools": e.tools,
                }
                for n, e in servers.items()
            }
        }
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".mcp-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=2)
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def put(self, name: str, entry: ServerEntry) -> None:
        servers = self.load()
        servers[check_server_name(name)] = entry
        self._save(servers)

    def remove(self, name: str) -> bool:
        servers = self.load()
        if name not in servers:
            return False
        del servers[name]
        self._save(servers)
        return True

    @staticmethod
    def unchanged(entry: ServerEntry) -> bool:
        """The program on disk is still the one the user approved."""
        try:
            return sha256_of(Path(entry.exe)) == entry.exe_sha256
        except OSError:
            return False
