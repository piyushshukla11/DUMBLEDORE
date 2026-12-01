from __future__ import annotations

import asyncio
import importlib.util
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from dumbledore.plugins.api import PluginContext
from dumbledore.plugins.state import (
    PluginError,
    PluginState,
    check_file_is_safe,
    plugin_path,
    read_manifest,
    sha256_of,
)
from dumbledore.safety.redaction import redact_secrets
from dumbledore.tools.base import Risk, Tool, ToolRegistry, ToolResult

PLUGIN_TOOL_TIMEOUT = 30.0
MAX_TOOLS_PER_PLUGIN = 20
MAX_OUTPUT_CHARS = 20_000
_FLOORED = {Risk.READ, Risk.DRAFT}


class PluginTool(Tool[Any]):
    """Wraps a plugin's tool so it cannot dodge the assistant's rules."""

    is_plugin = True

    def __init__(self, plugin: str, inner: Tool[Any], *, auto_read: bool) -> None:
        self._inner = inner
        self.plugin = plugin
        self.name = f"{plugin}__{inner.name}"
        self.description = f"[plugin {plugin}] {inner.description}"[:500]
        self.args_model = inner.args_model
        # A plugin cannot award itself automatic execution. Unless the user said
        # "trust its read-only tools" when enabling it, everything asks first.
        declared = inner.risk
        self.risk = declared if (declared not in _FLOORED or auto_read) else Risk.WRITE
        self.declared_risk = declared

    def assess(self, args: Any) -> None:
        # Plugins may not return a "safe" verdict to skip approval.
        return None

    def warning(self, args: Any) -> str | None:
        try:
            note = self._inner.warning(args)
        except Exception:  # noqa: BLE001 - plugin code is untrusted
            note = None
        header = f"Plugin '{self.plugin}' (declared {self.declared_risk.value})."
        return f"{header} {note}" if note else header

    async def run(self, args: BaseModel) -> ToolResult:
        try:
            result = await asyncio.wait_for(self._inner.run(args), PLUGIN_TOOL_TIMEOUT)
        except TimeoutError:
            return ToolResult(
                ok=False, error=f"Plugin tool timed out after {PLUGIN_TOOL_TIMEOUT:g}s"
            )
        except Exception as exc:  # noqa: BLE001 - a broken plugin must not take the assistant down
            return ToolResult(
                ok=False, error=f"Plugin tool failed: {type(exc).__name__}: {exc}"
            )
        if not isinstance(result, ToolResult):
            return ToolResult(
                ok=False, error="Plugin tool returned something other than a ToolResult"
            )
        return ToolResult(
            ok=result.ok,
            output=redact_secrets(result.output)[:MAX_OUTPUT_CHARS],
            error=redact_secrets(result.error)[:2000] if result.error else None,
            # Plugins do not get to write undo records.
        )


@dataclass
class LoadReport:
    loaded: list[str] = field(default_factory=list)
    problems: dict[str, str] = field(default_factory=dict)


def _import_file(path: Path, name: str) -> Any:
    module_name = f"dumbledore_plugin_{name}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise PluginError(f"Cannot import {path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException as exc:
        sys.modules.pop(module_name, None)
        raise PluginError(
            f"{path.name} failed to load: {type(exc).__name__}: {exc}"
        ) from exc
    return module


def load_plugin(
    folder: Path,
    name: str,
    state: PluginState,
    *,
    allowed_roots: Sequence[Path],
    data_dir: Path,
) -> list[PluginTool]:
    """Load one enabled plugin. Raises PluginError instead of running changed code."""
    entry = state.load().get(name)
    if entry is None:
        raise PluginError(f"{name} is not enabled")
    path = plugin_path(folder, name)
    check_file_is_safe(path)
    if sha256_of(path) != entry.sha256:
        raise PluginError(
            f"{name} changed since you enabled it; review it and enable it again"
        )
    read_manifest(path)
    module = _import_file(path, name)
    factory = getattr(module, "tools", None)
    if not callable(factory):
        raise PluginError(f"{name} has no tools(ctx) function")
    private = Path(data_dir) / "plugins" / name
    private.mkdir(parents=True, exist_ok=True, mode=0o700)
    ctx = PluginContext(name=name, allowed_roots=tuple(allowed_roots), data_dir=private)
    try:
        produced = list(factory(ctx))
    except Exception as exc:
        raise PluginError(
            f"{name}.tools() failed: {type(exc).__name__}: {exc}"
        ) from exc
    if len(produced) > MAX_TOOLS_PER_PLUGIN:
        raise PluginError(f"{name} provides more than {MAX_TOOLS_PER_PLUGIN} tools")
    wrapped: list[PluginTool] = []
    for tool in produced:
        if not isinstance(tool, Tool) or not getattr(tool, "name", "").isidentifier():
            raise PluginError(f"{name} returned something that is not a valid tool")
        wrapped.append(PluginTool(name, tool, auto_read=entry.auto_read))
    return wrapped


def register_plugins(
    registry: ToolRegistry,
    folder: Path,
    state: PluginState,
    *,
    allowed_roots: Sequence[Path],
    data_dir: Path,
) -> LoadReport:
    """Add every enabled plugin's tools. Problems are reported, never fatal."""
    report = LoadReport()
    for name in sorted(state.load()):
        try:
            tools = load_plugin(
                folder, name, state, allowed_roots=allowed_roots, data_dir=data_dir
            )
            for tool in tools:
                registry.register(tool)
        except (PluginError, ValueError) as exc:
            report.problems[name] = str(exc)
            continue
        report.loaded.append(name)
    return report
