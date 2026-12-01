from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import Enum
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from pydantic import BaseModel

if TYPE_CHECKING:
    from dumbledore.safety.classifier import Verdict


class Risk(str, Enum):
    READ = "read"
    DRAFT = "draft"
    WRITE = "write"
    DESTRUCTIVE = "destructive"


class ToolResult(BaseModel):
    ok: bool
    output: str = ""
    error: str | None = None
    # Extra data for the action log (never shown to the model).
    undo: dict[str, Any] | None = None


ArgsT = TypeVar("ArgsT", bound=BaseModel)


class Tool(ABC, Generic[ArgsT]):
    name: str
    description: str
    args_model: type[ArgsT]
    risk: Risk

    @abstractmethod
    async def run(self, args: ArgsT) -> ToolResult: ...

    def assess(self, args: ArgsT) -> Verdict | None:
        _ = args
        return None

    def warning(self, args: ArgsT) -> str | None:
        """Extra text shown next to the approval prompt."""
        _ = args
        return None

    def schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "risk": self.risk.value,
            "parameters": self.args_model.model_json_schema(),
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool[Any]] = {}

    def register(self, tool: Tool[Any]) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool[Any] | None:
        return self._tools.get(name)

    def list_tools(self) -> list[Tool[Any]]:
        return list(self._tools.values())

    def filtered(self, keep: Callable[[Tool[Any]], bool]) -> ToolRegistry:
        """A new registry holding only the tools for which keep() is true."""
        copy = ToolRegistry()
        for tool in self._tools.values():
            if keep(tool):
                copy.register(tool)
        return copy

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]
