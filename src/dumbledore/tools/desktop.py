from __future__ import annotations

from pydantic import BaseModel, Field

from dumbledore.desktop.control import (
    Blocked,
    ControlError,
    ControlSession,
    click_commands,
    detect_input_backend,
    key_commands,
    key_warning,
    launch_app,
    resolve_app,
    type_commands,
)
from dumbledore.safety.classifier import SafetyLevel, Verdict
from dumbledore.tools.base import Risk, Tool, ToolResult

_NO_UNDO = " (cannot be undone)"


class _DesktopTool:
    """Shared plumbing: backend lookup, kill switch and error handling."""

    def __init__(self, session: ControlSession, backend: str | None = None) -> None:
        self._session = session
        self._backend = backend

    def _backend_name(self) -> str:
        return self._backend or detect_input_backend()


class ClickArgs(BaseModel):
    x: int
    y: int
    button: str = "left"


class ClickTool(_DesktopTool, Tool[ClickArgs]):
    name = "desktop_click"
    description = "Move the mouse to screen coordinates and click."
    args_model = ClickArgs
    risk = Risk.DESTRUCTIVE

    def warning(self, args: ClickArgs) -> str | None:
        return f"Will {args.button}-click at ({args.x}, {args.y}) on your real screen."

    async def run(self, args: ClickArgs) -> ToolResult:
        try:
            cmds = click_commands(self._backend_name(), args.x, args.y, args.button)
            await self._session.perform(cmds)
        except ControlError as exc:
            return ToolResult(ok=False, error=str(exc))
        return ToolResult(ok=True, output=f"Clicked ({args.x}, {args.y}){_NO_UNDO}")


class TypeArgs(BaseModel):
    text: str = Field(..., min_length=1, max_length=500)


class TypeTool(_DesktopTool, Tool[TypeArgs]):
    name = "desktop_type"
    description = "Type text into the focused window. Never use for passwords."
    args_model = TypeArgs
    risk = Risk.DESTRUCTIVE

    def assess(self, args: TypeArgs) -> Verdict:
        try:
            type_commands("xdotool", args.text)
        except Blocked as exc:
            return Verdict(level=SafetyLevel.BLOCK, reasons=[str(exc)])
        except ControlError:
            pass  # reported properly when run
        return Verdict(level=SafetyLevel.ASK, reasons=["types into the focused window"])

    def warning(self, args: TypeArgs) -> str | None:
        return (
            "Will type this into whichever window has focus. If that is a password "
            f"field or a terminal, say no.\n  >>> {args.text!r}"
        )

    async def run(self, args: TypeArgs) -> ToolResult:
        try:
            cmds = type_commands(self._backend_name(), args.text)
            await self._session.perform(cmds)
        except ControlError as exc:
            return ToolResult(ok=False, error=str(exc))
        return ToolResult(
            ok=True, output=f"Typed {len(args.text)} characters{_NO_UNDO}"
        )


class KeyArgs(BaseModel):
    combo: str = Field(
        ..., min_length=1, max_length=40, description="e.g. ctrl+shift+t"
    )


class KeyTool(_DesktopTool, Tool[KeyArgs]):
    name = "desktop_key"
    description = "Press a key or shortcut such as ctrl+l, enter or alt+tab."
    args_model = KeyArgs
    risk = Risk.DESTRUCTIVE

    def assess(self, args: KeyArgs) -> Verdict:
        try:
            level, reason = key_warning(args.combo)
        except ControlError:
            return Verdict(level=SafetyLevel.ASK, reasons=["unrecognised key"])
        if level == "block":
            return Verdict(level=SafetyLevel.BLOCK, reasons=[reason or "blocked"])
        return Verdict(level=SafetyLevel.ASK, reasons=[reason or "sends a key press"])

    def warning(self, args: KeyArgs) -> str | None:
        try:
            level, reason = key_warning(args.combo)
        except ControlError:
            return None
        prefix = "HIGH RISK: " if level == "high" else ""
        return f"{prefix}Will press {args.combo}." + (f" {reason}." if reason else "")

    async def run(self, args: KeyArgs) -> ToolResult:
        try:
            level, reason = key_warning(args.combo)
            if level == "block":
                return ToolResult(ok=False, error=f"Blocked: {reason}")
            cmds = key_commands(self._backend_name(), args.combo)
            await self._session.perform(cmds)
        except ControlError as exc:
            return ToolResult(ok=False, error=str(exc))
        return ToolResult(ok=True, output=f"Pressed {args.combo}{_NO_UNDO}")


class OpenAppArgs(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)


class OpenAppTool(_DesktopTool, Tool[OpenAppArgs]):
    name = "desktop_open_app"
    description = "Start a program by name (no arguments), for example firefox."
    args_model = OpenAppArgs
    risk = Risk.DESTRUCTIVE

    def warning(self, args: OpenAppArgs) -> str | None:
        return f"Will start the program {args.name!r}."

    async def run(self, args: OpenAppArgs) -> ToolResult:
        try:
            path = resolve_app(args.name)
            await self._session.perform([])
            launch_app(path)
        except ControlError as exc:
            return ToolResult(ok=False, error=str(exc))
        return ToolResult(ok=True, output=f"Started {args.name}{_NO_UNDO}")
