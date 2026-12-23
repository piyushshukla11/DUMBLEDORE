from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from dumbledore.desktop.capture import CaptureError, Region, capture_screen
from dumbledore.desktop.focus import read_focus
from dumbledore.desktop.vision import DEFAULT_QUESTION, VisionClient, describe_image
from dumbledore.llm_errors import LLMError
from dumbledore.safety.redaction import redact_secrets
from dumbledore.tools.base import Risk, Tool, ToolResult


class LookAtScreenArgs(BaseModel):
    question: str = Field(default=DEFAULT_QUESTION, max_length=500)
    region: str | None = Field(default=None, description="x,y,width,height")
    keep: bool = Field(default=False, description="Keep the screenshot file")


class LookAtScreenTool(Tool[LookAtScreenArgs]):
    name = "look_at_screen"
    description = (
        "Take a screenshot and describe it with a local vision model. "
        "Returns text only. The user is asked before every use."
    )
    args_model = LookAtScreenArgs
    # A screen can show anything, so this always asks first.
    risk = Risk.WRITE

    def __init__(self, llm: VisionClient, data_dir: Path, vision_model: str) -> None:
        self._llm = llm
        self._dir = Path(data_dir) / "captures"
        self._model = vision_model

    async def run(self, args: LookAtScreenArgs) -> ToolResult:
        try:
            region = Region.parse(args.region) if args.region else None
            image = await capture_screen(self._dir, region=region, scale=0.5)
        except CaptureError as exc:
            return ToolResult(ok=False, error=str(exc))
        try:
            text = await describe_image(
                self._llm, image, args.question, model=self._model
            )
        except (LLMError, OSError) as exc:
            return ToolResult(ok=False, error=f"The vision model failed: {exc}")
        finally:
            if not args.keep:
                image.unlink(missing_ok=True)
        return ToolResult(ok=True, output=text)


class ReadFocusArgs(BaseModel):
    pass


class ReadFocusTool(Tool[ReadFocusArgs]):
    name = "read_highlighted"
    description = (
        "Read the text the user highlighted on screen, or if nothing was highlighted "
        "just now, the words around the mouse pointer. Use for 'this', 'what does this "
        "mean', 'explain this'. The user is asked before every use."
    )
    args_model = ReadFocusArgs
    # It reads what is on the screen, like a screenshot, so it asks first.
    risk = Risk.WRITE

    def __init__(self, data_dir: Path, allow_cursor: bool = True) -> None:
        self._dir = Path(data_dir) / "captures"
        self._allow_cursor = allow_cursor

    async def run(self, args: ReadFocusArgs) -> ToolResult:
        try:
            found = await read_focus(self._dir, allow_cursor=self._allow_cursor)
        except CaptureError as exc:
            return ToolResult(ok=False, error=str(exc))
        if found is None:
            hint = (
                "Nothing is highlighted and no words were found under the pointer."
                if self._allow_cursor
                else "Nothing is highlighted. Highlight the text first."
            )
            return ToolResult(ok=False, error=hint)
        where = (
            "Highlighted text"
            if found.source == "selection"
            else "Text near the pointer"
        )
        return ToolResult(ok=True, output=f"{where}:\n{redact_secrets(found.text)}")
