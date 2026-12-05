from __future__ import annotations

import ast
import asyncio
import difflib
import hashlib
import os
import re
import shlex
import signal
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from dumbledore.safety.display import clean
from dumbledore.safety.redaction import redact_secrets
from dumbledore.tools.base import Risk, Tool, ToolResult
from dumbledore.tools.files import (
    MAX_WRITE_BYTES,
    _backup_original,
    _check_target,
    _write_temp,
)
from dumbledore.tools.paths import PathAccessError, is_sensitive_path, validate_path
from dumbledore.tools.syntax import broken_note

MAX_MAP_FILES = 1500
MAX_MAP_CHARS = 30_000
MAX_FILE_BYTES = 400_000
MAX_EDITS = 20
DIFF_CHARS = 3_000
TEST_TIMEOUT = 300.0
MAX_TEST_OUTPUT = 12_000

SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", "env",
    "dist", "build", "target", ".mypy_cache", ".pytest_cache", ".ruff_cache",
    ".tox", ".idea", ".gradle", "vendor", ".next",
}  # fmt: skip

# language -> (line pattern, how to label a match)
_PATTERNS: dict[str, re.Pattern[str]] = {
    ".js": re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(function|class)\s+\*?\s*([A-Za-z_$][\w$]*)"),
    ".ts": re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?(?:async\s+)?(function|class|interface|enum|type)\s+([A-Za-z_$][\w$]*)"),
    ".go": re.compile(r"^(func)\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)|^(type)\s+([A-Za-z_]\w*)\s+(?:struct|interface)"),
    ".rs": re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(fn|struct|enum|trait|impl)\s+([A-Za-z_]\w*)"),
    ".java": re.compile(r"^\s*(?:public\s+|private\s+|protected\s+|static\s+|final\s+|abstract\s+)*(class|interface|enum|record)\s+([A-Za-z_]\w*)"),
    ".kt": re.compile(r"^\s*(?:public\s+|private\s+|internal\s+|data\s+|open\s+|abstract\s+|suspend\s+)*(class|interface|object|fun)\s+([A-Za-z_]\w*)"),
}  # fmt: skip
_PATTERNS[".jsx"] = _PATTERNS[".js"]
_PATTERNS[".mjs"] = _PATTERNS[".js"]
_PATTERNS[".tsx"] = _PATTERNS[".ts"]


def _python_symbols(source: str) -> list[str]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    lines: list[str] = []

    def signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
        try:
            args = ast.unparse(node.args)
        except Exception:  # noqa: BLE001 - a weird node must not break the map
            args = "..."
        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        return f"{prefix} {node.name}({args[:80]})"

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            lines.append(f"class {node.name} (line {node.lineno})")
            for child in node.body:
                if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                    lines.append(f"  {signature(child)} (line {child.lineno})")
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            lines.append(f"{signature(node)} (line {node.lineno})")
    return lines


def _other_symbols(suffix: str, source: str) -> list[str]:
    pattern = _PATTERNS.get(suffix)
    if pattern is None:
        return []
    found: list[str] = []
    for number, line in enumerate(source.splitlines(), 1):
        match = pattern.match(line)
        if match:
            groups = [g for g in match.groups() if g]
            if len(groups) >= 2:
                found.append(f"{groups[0]} {groups[1]} (line {number})")
        if len(found) >= 200:
            break
    return found


def symbols_of(path: Path, source: str) -> list[str]:
    if path.suffix == ".py":
        return _python_symbols(source)
    return _other_symbols(path.suffix, source)


def _walk(root: Path, allowed_roots: Sequence[Path]) -> list[Path]:
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")
        )
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if path.is_symlink() or is_sensitive_path(path):
                continue
            if path.suffix == ".py" or path.suffix in _PATTERNS:
                files.append(path)
            if len(files) >= MAX_MAP_FILES:
                return files
    return files


def build_repo_map(
    root: Path, allowed_roots: Sequence[Path], *, max_chars: int = MAX_MAP_CHARS
) -> str:
    out: list[str] = []
    total = 0
    skipped = 0
    for path in _walk(root, allowed_roots):
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                skipped += 1
                continue
            source = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        symbols = symbols_of(path, source)
        if not symbols:
            continue
        block = [str(path.relative_to(root)), *[f"  {s}" for s in symbols[:60]]]
        text = "\n".join(block)
        if total + len(text) > max_chars:
            out.append("[map cut short: use a subfolder to see more]")
            break
        out.append(text)
        total += len(text) + 1
    if skipped:
        out.append(f"[{skipped} very large file(s) skipped]")
    return (
        redact_secrets("\n".join(out))
        or "No source files with recognised symbols found."
    )


class RepoMapArgs(BaseModel):
    path: str = "."
    max_chars: int = Field(default=12_000, gt=500, le=MAX_MAP_CHARS)


class RepoMapTool(Tool[RepoMapArgs]):
    name = "repo_map"
    description = (
        "Outline a project: each source file with its classes and functions and their line "
        "numbers. Use it first to find where something lives, then read_file the part you need."
    )
    args_model = RepoMapArgs
    risk = Risk.READ

    def __init__(self, allowed_roots: Sequence[Path]) -> None:
        self._roots = list(allowed_roots)

    async def run(self, args: RepoMapArgs) -> ToolResult:
        try:
            root = validate_path(args.path, self._roots)
        except PathAccessError as exc:
            return ToolResult(ok=False, error=str(exc))
        if not root.is_dir():
            return ToolResult(ok=False, error=f"Not a folder: {root}")
        text = await asyncio.to_thread(
            build_repo_map, root, self._roots, max_chars=args.max_chars
        )
        return ToolResult(ok=True, output=text)


# ---- patching ------------------------------------------------------------------


class Edit(BaseModel):
    old: str = Field(
        ...,
        min_length=1,
        max_length=20_000,
        description="Exact text to replace; must appear once",
    )
    new: str = Field(..., max_length=20_000)


class ApplyPatchArgs(BaseModel):
    path: str = Field(..., min_length=1)
    edits: list[Edit] = Field(..., min_length=1, max_length=MAX_EDITS)


class PatchError(Exception):
    pass


def apply_edits(original: str, edits: Sequence[Edit]) -> str:
    """Apply each edit in order. Every `old` must match exactly once, or nothing changes."""
    text = original
    for number, edit in enumerate(edits, 1):
        count = text.count(edit.old)
        if count == 0:
            raise PatchError(
                f"Edit {number}: the text to replace was not found. Read the file again and "
                "copy it exactly, including spaces and line breaks."
            )
        if count > 1:
            raise PatchError(
                f"Edit {number}: the text to replace appears {count} times. Include more "
                "surrounding lines so it matches exactly once."
            )
        text = text.replace(edit.old, edit.new, 1)
    return text


def unified_diff(path: str, before: str, after: str, limit: int = DIFF_CHARS) -> str:
    diff = "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            n=2,
        )
    )
    diff = clean(redact_secrets(diff))
    return diff if len(diff) <= limit else diff[:limit] + "\n[diff cut short]"


class ApplyPatchTool(Tool[ApplyPatchArgs]):
    name = "apply_patch"
    description = (
        "Change a text file with exact search-and-replace edits. Each `old` must match one place "
        "in the file exactly. The user sees the diff and approves it, the original is backed up, "
        "and the change can be undone with `dumbledore undo`."
    )
    args_model = ApplyPatchArgs
    risk = Risk.WRITE

    def __init__(self, allowed_roots: Sequence[Path], data_dir: Path) -> None:
        self._roots = list(allowed_roots)
        self._data_dir = Path(data_dir)

    def _plan(self, args: ApplyPatchArgs) -> tuple[Path, str, str]:
        target = _check_target(args.path, self._roots, self._data_dir, "Path")
        if not target.is_file():
            raise PatchError(f"No such file: {target}")
        if target.stat().st_size > MAX_FILE_BYTES:
            raise PatchError("That file is too large to patch safely")
        # newline="" keeps Windows line endings exactly as they are.
        with target.open(encoding="utf-8", newline="") as handle:
            before = handle.read()
        after = apply_edits(before, args.edits)
        if after == before:
            raise PatchError("The edits would not change the file")
        if len(after.encode("utf-8")) > MAX_WRITE_BYTES:
            raise PatchError("The result would be larger than 1 MB")
        return target, before, after

    def warning(self, args: ApplyPatchArgs) -> str | None:
        try:
            target, before, after = self._plan(args)
        except (PatchError, PathAccessError, OSError, UnicodeDecodeError) as exc:
            return f"This patch will not apply: {clean(str(exc))}"
        return f"Changes to {target.name}:\n{unified_diff(target.name, before, after)}"

    async def run(self, args: ApplyPatchArgs) -> ToolResult:
        try:
            target, before, after = self._plan(args)
        except (PatchError, PathAccessError, OSError, UnicodeDecodeError) as exc:
            return ToolResult(ok=False, error=str(exc))
        try:
            token, backup_sha = _backup_original(target, self._data_dir / "backups")
            mode = target.stat().st_mode & 0o7777
            tmp = _write_temp(target.parent, after.encode("utf-8"), mode)
            try:
                os.replace(tmp, target)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        except OSError as exc:
            return ToolResult(ok=False, error=f"Failed to write {target}: {exc}")
        undo = {
            "kind": "write",
            "path": str(target),
            "existed": True,
            "backup": token,
            "backup_sha": backup_sha,
            "after_sha": hashlib.sha256(after.encode("utf-8")).hexdigest(),
        }
        added = after.count("\n") - before.count("\n")
        return ToolResult(
            ok=True,
            output=f"Patched {target} ({len(args.edits)} edit(s), {added:+d} lines)"
            + broken_note(target, after, before),
            undo=undo,
        )


# ---- running tests ----------------------------------------------------------------


def detect_test_command(root: Path) -> list[str] | None:
    """A sensible default for the project, or None if nothing is recognised."""
    if (
        (root / "pytest.ini").is_file()
        or (root / "tests").is_dir()
        or (root / "pyproject.toml").is_file()
    ):
        return [
            "python3",
            "-m",
            "pytest",
            "-q",
            "-x",
            "--no-header",
            "-p",
            "no:cacheprovider",
        ]
    if (root / "Cargo.toml").is_file():
        return ["cargo", "test", "--quiet"]
    if (root / "go.mod").is_file():
        return ["go", "test", "./..."]
    return None


class RunTestsArgs(BaseModel):
    target: str | None = Field(
        default=None, description="A test file or folder inside the project"
    )


class RunTestsTool(Tool[RunTestsArgs]):
    name = "run_tests"
    description = (
        "Run the project's test suite (or one test file) and return the result. The command is "
        "fixed by the user's settings, not chosen by the model."
    )
    args_model = RunTestsArgs
    # Tests execute project code, so this always asks, and only from the user's own terminal:
    # voice and phone requests do not get it unless the user opts in with --allow-actions.
    risk = Risk.WRITE
    needs_terminal = True

    def __init__(
        self, allowed_roots: Sequence[Path], test_command: str | None = None
    ) -> None:
        self._roots = list(allowed_roots)
        self._configured = shlex.split(test_command) if test_command else None

    def _command(self, args: RunTestsArgs) -> tuple[list[str], Path]:
        if not self._roots:
            raise PathAccessError("No allowed folders configured")
        try:
            root = validate_path(".", self._roots)
        except PathAccessError:
            root = validate_path(self._roots[0], self._roots)
        base = self._configured or detect_test_command(root)
        if base is None:
            raise PathAccessError(
                "I could not tell how to run this project's tests. Set DUMBLEDORE_TEST_COMMAND, "
                "for example 'python3 -m pytest -q'."
            )
        cmd = list(base)
        if args.target:
            target = validate_path(args.target, self._roots)
            cmd.append(str(target))
        return cmd, root

    def warning(self, args: RunTestsArgs) -> str | None:
        try:
            cmd, root = self._command(args)
        except PathAccessError as exc:
            return f"Cannot run tests: {clean(str(exc))}"
        return f"Will run in {root}: {clean(' '.join(shlex.quote(c) for c in cmd))}"

    async def run(self, args: RunTestsArgs) -> ToolResult:
        try:
            cmd, root = self._command(args)
        except PathAccessError as exc:
            return ToolResult(ok=False, error=str(exc))
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(root),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            return ToolResult(ok=False, error=f"Could not start {cmd[0]}: {exc}")
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=TEST_TIMEOUT)
        except TimeoutError:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()
            return ToolResult(
                ok=False, error=f"Tests timed out after {TEST_TIMEOUT:.0f}s"
            )
        text = redact_secrets(out.decode("utf-8", errors="replace"))
        if len(text) > MAX_TEST_OUTPUT:
            head = MAX_TEST_OUTPUT // 4
            text = (
                text[:head]
                + "\n[... middle of the output left out ...]\n"
                + text[-(MAX_TEST_OUTPUT - head) :]
            )
        passed = proc.returncode == 0
        return ToolResult(
            ok=passed,
            output=text,
            error=None if passed else f"Tests failed (exit code {proc.returncode})",
        )
