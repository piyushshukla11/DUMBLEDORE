from __future__ import annotations

import asyncio
import os
import signal
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from dumbledore.agent.loop import ChatClient
from dumbledore.desktop.control import ControlSession
from dumbledore.retrieval.search import search_index
from dumbledore.retrieval.store import IndexStore
from dumbledore.safety.classifier import SafetyLevel, Verdict, classify
from dumbledore.tools.apps import OpenAppTool as InstalledAppTool
from dumbledore.tools.base import Risk, Tool, ToolRegistry, ToolResult
from dumbledore.tools.code import ApplyPatchTool, RepoMapTool, RunTestsTool
from dumbledore.tools.desktop import ClickTool, KeyTool, OpenAppTool, TypeTool
from dumbledore.tools.files import MoveFileTool, WriteFileTool
from dumbledore.tools.find import FindFileTool
from dumbledore.tools.git import (
    BranchSummaryTool,
    CommitMessageTool,
    ExplainDiffTool,
    GitDiffTool,
    GitLogTool,
    GitStatusTool,
)
from dumbledore.tools.logs import AnalyzeLogTool
from dumbledore.tools.memory import ForgetTool, RecallTool, RememberTool
from dumbledore.tools.paths import PathAccessError, validate_path
from dumbledore.tools.reminders import AddReminderTool, ListRemindersTool
from dumbledore.tools.screen import LookAtScreenTool, ReadFocusTool
from dumbledore.tools.summarize import SummarizeTool
from dumbledore.tools.web import OpenSiteTool

MAX_COMMAND_OUTPUT_CHARS = 20_000


class ReadFileArgs(BaseModel):
    path: str = Field(..., min_length=1)
    max_bytes: int = Field(default=64_000, gt=0, le=512_000)


class ReadFileTool(Tool[ReadFileArgs]):
    name = "read_file"
    description = "Read a UTF-8 text file from disk."
    args_model = ReadFileArgs
    risk = Risk.READ

    def __init__(self, allowed_roots: Sequence[Path] | None = None) -> None:
        self._allowed_roots = (
            list(allowed_roots) if allowed_roots is not None else [Path.cwd()]
        )

    async def run(self, args: ReadFileArgs) -> ToolResult:
        try:
            target = validate_path(args.path, self._allowed_roots)
        except PathAccessError as exc:
            return ToolResult(ok=False, error=str(exc))

        if not target.exists():
            return ToolResult(
                ok=False,
                error=f"File not found: {target}. Use list_dir to see what is there.",
            )
        if not target.is_file():
            return ToolResult(ok=False, error=f"Not a regular file: {target}")

        try:
            with target.open("rb") as handle:
                raw = handle.read(args.max_bytes + 1)
        except OSError as exc:
            return ToolResult(ok=False, error=f"Failed to read {target}: {exc}")

        truncated = len(raw) > args.max_bytes
        text = raw[: args.max_bytes].decode("utf-8", errors="replace")
        if truncated:
            text += f"\n[truncated at {args.max_bytes} bytes]"
        return ToolResult(ok=True, output=text)


class ListDirArgs(BaseModel):
    path: str = "."


class ListDirTool(Tool[ListDirArgs]):
    name = "list_dir"
    description = "List entries in a directory."
    args_model = ListDirArgs
    risk = Risk.READ

    def __init__(self, allowed_roots: Sequence[Path] | None = None) -> None:
        self._allowed_roots = (
            list(allowed_roots) if allowed_roots is not None else [Path.cwd()]
        )

    async def run(self, args: ListDirArgs) -> ToolResult:
        try:
            target = validate_path(args.path, self._allowed_roots)
        except PathAccessError as exc:
            return ToolResult(ok=False, error=str(exc))

        if not target.exists():
            return ToolResult(ok=False, error=f"Directory not found: {target}")
        if not target.is_dir():
            return ToolResult(ok=False, error=f"Not a directory: {target}")

        try:
            entries = sorted(target.iterdir(), key=lambda p: p.name)
        except OSError as exc:
            return ToolResult(ok=False, error=f"Failed to list {target}: {exc}")

        lines = [
            f"{entry.name}/" if entry.is_dir() else entry.name for entry in entries
        ]
        return ToolResult(ok=True, output="\n".join(lines))


class RunCommandArgs(BaseModel):
    command: str = Field(..., min_length=1)
    timeout: float = Field(default=30.0, gt=0, le=300.0)
    cwd: str | None = None


def _cap_output(text: str, max_chars: int = MAX_COMMAND_OUTPUT_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    omitted = len(text) - max_chars
    return f"{text[:head]}\n[truncated {omitted} characters]\n{text[-tail:]}"


class RunCommandTool(Tool[RunCommandArgs]):
    name = "run_command"
    description = "Run a shell command and return its output."
    args_model = RunCommandArgs
    risk = Risk.WRITE

    def __init__(self, allowed_roots: Sequence[Path] | None = None) -> None:
        self._allowed_roots = list(allowed_roots) if allowed_roots is not None else None

    def _working_dir(self, args: RunCommandArgs) -> Path:
        """Where the command will run. Must be inside the allowed folders."""
        if self._allowed_roots is None:
            return Path(args.cwd).expanduser() if args.cwd else Path.cwd()
        if args.cwd:
            return validate_path(args.cwd, self._allowed_roots)
        # No folder given: run where the user is if that is allowed, else in the
        # first allowed folder, so a command can never start outside them.
        try:
            return validate_path(".", self._allowed_roots)
        except PathAccessError:
            if not self._allowed_roots:
                raise
            return validate_path(self._allowed_roots[0], self._allowed_roots)

    def assess(self, args: RunCommandArgs) -> Verdict:
        try:
            cwd = self._working_dir(args)
        except PathAccessError as exc:
            return Verdict(
                level=SafetyLevel.BLOCK,
                reasons=[f"Working folder is not allowed: {exc}"],
            )
        return classify(args.command, allowed_roots=self._allowed_roots, cwd=cwd)

    async def run(self, args: RunCommandArgs) -> ToolResult:
        try:
            cwd_path = self._working_dir(args)
        except PathAccessError as exc:
            return ToolResult(
                ok=False, error=f"Blocked: working folder is not allowed: {exc}"
            )
        verdict = classify(
            args.command, allowed_roots=self._allowed_roots, cwd=cwd_path
        )
        if verdict.level == SafetyLevel.BLOCK:
            reasons = "; ".join(verdict.reasons) or "blocked by safety classifier"
            return ToolResult(
                ok=False, error=f"Blocked by safety classifier: {reasons}"
            )

        cwd = str(cwd_path)
        try:
            proc = await asyncio.create_subprocess_shell(
                args.command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
                start_new_session=True,
            )
        except OSError as exc:
            return ToolResult(ok=False, error=f"Failed to start command: {exc}")

        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(),
                timeout=args.timeout,
            )
        except TimeoutError:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()
            return ToolResult(
                ok=False,
                error=f"Command timed out after {args.timeout}s",
            )

        stdout = stdout_bytes.decode("utf-8", errors="replace")
        stderr = stderr_bytes.decode("utf-8", errors="replace")
        parts = [part for part in (stdout.rstrip(), stderr.rstrip()) if part]
        output = _cap_output("\n".join(parts))

        if proc.returncode != 0:
            return ToolResult(
                ok=False,
                output=output,
                error=f"Command exited with code {proc.returncode}",
            )
        return ToolResult(ok=True, output=output)


class SearchFilesArgs(BaseModel):
    query: str = Field(..., min_length=1)
    limit: int = Field(default=5, gt=0, le=20)


class SearchFilesTool(Tool[SearchFilesArgs]):
    name = "search_files"
    description = "Search indexed project files by keyword or natural-language query."
    args_model = SearchFilesArgs
    risk = Risk.READ

    def __init__(
        self,
        data_dir: Path,
        allowed_roots: Sequence[Path] | None = None,
    ) -> None:
        self._data_dir = data_dir
        self._allowed_roots = list(allowed_roots) if allowed_roots is not None else None

    async def run(self, args: SearchFilesArgs) -> ToolResult:
        db_path = self._data_dir / "index.db"
        if not db_path.is_file():
            return ToolResult(
                ok=True,
                output="No files indexed yet, so search finds nothing. Use list_dir, "
                "repo_map or read_file instead.",
            )
        store = IndexStore(db_path)
        try:
            response = await search_index(
                store,
                args.query,
                limit=args.limit,
                allowed_roots=self._allowed_roots,
            )
        finally:
            store.close()

        if not response.results:
            return ToolResult(ok=True, output="No matching files found.")
        lines = [
            f"{r.path}:{r.start_line}-{r.end_line} (score={r.score:.4f}): {r.snippet}"
            for r in response.results
        ]
        return ToolResult(ok=True, output="\n".join(lines))


def register_builtin_tools(
    registry: ToolRegistry,
    *,
    allowed_roots: Sequence[Path] | None = None,
    data_dir: Path | None = None,
    llm: ChatClient | None = None,
    context_tokens: int = 6000,
    screen_capture: bool = False,
    vision_model: str = "qwen2.5vl:7b",
    desktop_session: ControlSession | None = None,
    test_command: str | None = None,
    site_shortcuts: dict[str, str] | None = None,
    trusted_sites: Sequence[str] = (),
    trusted_apps: Sequence[str] = (),
    vision_llm: Any = None,
) -> ToolRegistry:
    registry.register(ReadFileTool(allowed_roots=allowed_roots))
    registry.register(ListDirTool(allowed_roots=allowed_roots))
    registry.register(RunCommandTool(allowed_roots=allowed_roots))
    registry.register(FindFileTool(allowed_roots=allowed_roots))
    if data_dir is not None:
        registry.register(
            SearchFilesTool(data_dir=data_dir, allowed_roots=allowed_roots)
        )
    roots = list(allowed_roots) if allowed_roots is not None else [Path.cwd()]
    if data_dir is not None:
        registry.register(WriteFileTool(roots, data_dir))
        registry.register(MoveFileTool(roots, data_dir))
        registry.register(ApplyPatchTool(roots, data_dir))
        registry.register(RememberTool(data_dir))
        registry.register(RecallTool(data_dir))
        registry.register(ForgetTool(data_dir))
        registry.register(AddReminderTool(data_dir))
        registry.register(ListRemindersTool(data_dir))
    registry.register(RepoMapTool(roots))
    registry.register(RunTestsTool(roots, test_command))
    registry.register(OpenSiteTool(site_shortcuts, trusted_sites))
    registry.register(InstalledAppTool(trusted_apps))
    registry.register(GitStatusTool(roots))
    registry.register(GitDiffTool(roots))
    registry.register(GitLogTool(roots))
    registry.register(AnalyzeLogTool(llm, roots))
    if desktop_session is not None:
        registry.register(ClickTool(desktop_session))
        registry.register(TypeTool(desktop_session))
        registry.register(KeyTool(desktop_session))
        registry.register(OpenAppTool(desktop_session))
    if llm is not None:
        registry.register(SummarizeTool(llm, roots, context_tokens))
        registry.register(CommitMessageTool(llm, roots))
        registry.register(ExplainDiffTool(llm, roots))
        registry.register(BranchSummaryTool(llm, roots))
    # The screen is described by its own client for the vision model, so it works whatever
    # drives the agent (a model, or a fixed rule for a plain request).
    looker = vision_llm or llm
    if screen_capture and data_dir is not None and looker is not None:
        registry.register(LookAtScreenTool(looker, data_dir, vision_model))
    if data_dir is not None:
        # Highlighted text needs no screenshot; the words under the pointer do, so that
        # part is only on when screen capture is.
        registry.register(ReadFocusTool(data_dir, allow_cursor=screen_capture))
    return registry
