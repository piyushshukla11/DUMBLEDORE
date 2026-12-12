"""Find files by name, the way a person asks for them: "find my resume"."""

from __future__ import annotations

import asyncio
import os
import re
import time
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from dumbledore.tools.base import Risk, Tool, ToolResult
from dumbledore.tools.paths import PathAccessError, validate_path

# Folders that hold program files rather than the user's own: searching them is slow and
# fills the answer with noise.
SKIP_DIRS = frozenset(
    {"node_modules", "__pycache__", "venv", "site-packages", "build", "dist", "target"}
)
MAX_RESULTS = 10
MAX_ENTRIES = 200_000
MAX_SECONDS = 4.0


def name_words(text: str) -> list[str]:
    return [w for w in re.split(r"[^a-z0-9]+", text.lower()) if w]


class FindFileArgs(BaseModel):
    name: str = Field(..., min_length=2, max_length=100)
    folder: str = "~"


class FindFileTool(Tool[FindFileArgs]):
    name = "find_file"
    description = "Find files or folders by words in their name (not their contents), newest first."
    args_model = FindFileArgs
    risk = Risk.READ

    def __init__(self, allowed_roots: Sequence[Path] | None = None) -> None:
        self._allowed_roots = (
            list(allowed_roots) if allowed_roots is not None else [Path.cwd()]
        )

    async def run(self, args: FindFileArgs) -> ToolResult:
        try:
            root = validate_path(args.folder, self._allowed_roots)
        except PathAccessError as exc:
            return ToolResult(ok=False, error=str(exc))
        words = name_words(args.name)
        if not words:
            return ToolResult(ok=False, error="No words to look for.")
        found, complete = await asyncio.to_thread(self._walk, root, words)
        if not found:
            note = "" if complete else " (stopped early: the folder is very large)"
            return ToolResult(
                ok=True, output=f"No file named like {args.name!r} in {root}{note}."
            )
        found.sort(key=lambda item: item[0], reverse=True)
        lines = [str(path) for _mtime, path in found[:MAX_RESULTS]]
        head = f"Found {len(found)} matching {args.name!r}, newest first"
        if not complete:
            head += " (stopped early: the folder is very large)"
        return ToolResult(ok=True, output=head + ":\n" + "\n".join(lines))

    def _walk(
        self, root: Path, words: list[str]
    ) -> tuple[list[tuple[float, Path]], bool]:
        found: list[tuple[float, Path]] = []
        seen = 0
        started = time.monotonic()
        for folder, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS]
            for entry in [*dirs, *files]:
                seen += 1
                squashed = "".join(name_words(entry))
                if not all(word in squashed for word in words):
                    continue
                path = Path(folder) / entry
                try:
                    validate_path(path, self._allowed_roots)  # secret files stay hidden
                    found.append((path.stat().st_mtime, path))
                except (PathAccessError, OSError):
                    continue
            if seen > MAX_ENTRIES or time.monotonic() - started > MAX_SECONDS:
                return found, False
        return found, True
