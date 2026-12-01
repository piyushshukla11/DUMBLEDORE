"""What a plugin file may import.

    from dumbledore.plugins.api import BaseModel, Risk, Tool, ToolResult

A plugin is one Python file in the plugins folder. It sets NAME (the same as
its file name), VERSION and DESCRIPTION as plain strings, and defines
`tools(ctx)` returning the tools it provides.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from dumbledore.tools.base import Risk, Tool, ToolResult
from dumbledore.tools.paths import PathAccessError, validate_path


@dataclass(frozen=True)
class PluginContext:
    """What the assistant lends to a plugin."""

    name: str
    allowed_roots: tuple[Path, ...]
    data_dir: Path  # a private folder only for this plugin

    def validate_path(self, raw: str) -> Path:
        """Resolve a path the same way the built-in file tools do."""
        return validate_path(raw, list(self.allowed_roots))


__all__ = [
    "BaseModel",
    "Field",
    "PathAccessError",
    "PluginContext",
    "Risk",
    "Sequence",
    "Tool",
    "ToolResult",
]
