"""Tool output as something worth hearing: a folder of 80 names is not read out whole."""

from __future__ import annotations

from pathlib import Path

SAY_AT_MOST = 5
LONGEST_NAME = 40


def _short(name: str) -> str:
    return (
        name if len(name) <= LONGEST_NAME else name[: LONGEST_NAME - 3].rstrip() + "..."
    )


def _newest_first(folder: str | None, names: list[str]) -> list[str]:
    if not folder:
        return names
    base = Path(folder).expanduser()

    def age(name: str) -> float:
        try:
            return (base / name).stat().st_mtime
        except OSError:
            return 0.0

    return sorted(names, key=age, reverse=True)


def _names(items: list[str]) -> str:
    shown = [_short(item) for item in items[:SAY_AT_MOST]]
    if len(shown) == 1:
        return shown[0]
    return ", ".join(shown[:-1]) + " and " + shown[-1]


def speakable(tool: str, output: str, args: dict | None = None) -> str:
    """A short spoken version of a tool's output, or the output itself."""
    lines = [line for line in output.splitlines() if line.strip()]
    if tool == "list_dir":
        if not lines:
            return "That folder is empty."
        names = [line.rstrip("/") for line in lines if not line.startswith(".")]
        if not names:
            return f"It only has {len(lines)} hidden items."
        names = _newest_first((args or {}).get("path"), names)
        extra = len(names) - SAY_AT_MOST
        more = f", and {extra} more" if extra > 0 else ""
        return f"{len(names)} items, newest first: {_names(names)}{more}."
    if tool == "find_file" and len(lines) > 1:
        paths = [Path(line) for line in lines[1:]]
        newest = paths[0]
        others = [p.name for p in paths[1:]]
        rest = f" Others: {_names(others)}." if others else ""
        count = len(paths)
        head = "Found one" if count == 1 else f"Found {lines[0].split()[1]}"
        return f"{head}. The newest is {newest.name}, in {newest.parent}.{rest}"
    return output
