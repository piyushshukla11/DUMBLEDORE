"""Does a file still parse after an edit? Nothing is imported or run.

A model that breaks a file with an edit usually does not notice. Telling it in the tool
result lets it fix the mistake while it still has the context.
"""

from __future__ import annotations

import ast
import json
import tomllib
import warnings
from collections.abc import Callable
from pathlib import Path


def _python(text: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ast.parse(text)


_PARSERS: dict[str, Callable[[str], object]] = {
    ".py": _python,
    ".json": json.loads,
    ".toml": tomllib.loads,
}


def parse_problem(path: Path, text: str) -> str | None:
    """Why the text does not parse, or None if it does or the type is not checked."""
    parse = _PARSERS.get(path.suffix.lower())
    if parse is None:
        return None
    try:
        parse(text.removeprefix("﻿"))
    except SyntaxError as exc:
        return f"{exc.msg} (line {exc.lineno})"
    except (ValueError, RecursionError, MemoryError) as exc:
        return str(exc).splitlines()[0] if str(exc) else type(exc).__name__
    return None


def broken_note(path: Path, after: str, before: str | None = None) -> str:
    """A warning to add to an edit's result, only when the edit is what broke the file."""
    problem = parse_problem(path, after)
    if problem is None or (before is not None and parse_problem(path, before)):
        return ""
    return (
        f"\nWarning: {path.name} does not parse after this change: {problem}. "
        "Fix it before finishing."
    )
