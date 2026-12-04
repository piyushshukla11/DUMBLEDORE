from __future__ import annotations

import asyncio
import os
import re
import signal
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, Field

from dumbledore.agent.loop import ChatClient
from dumbledore.llm_errors import LLMError
from dumbledore.safety.redaction import redact_secrets
from dumbledore.tools.base import Risk, Tool, ToolResult
from dumbledore.tools.paths import PathAccessError, is_sensitive_path, validate_path
from dumbledore.tools.summarize import ask_about_data

GIT_TIMEOUT = 10.0
MAX_GIT_OUTPUT = 200_000
HUNK_LINE_CAP = 40
DIFF_CHAR_BUDGET = 12_000

# Options that stop a repository's own config from running programs
# (fsmonitor hooks, external diff drivers) or from taking locks.
_GIT_PREFIX = [
    "git",
    "--no-optional-locks",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.pager=cat",
    "-c",
    "diff.external=",
]

_DROPPED_NAMES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "cargo.lock",
    "pipfile.lock",
    "composer.lock",
    "gemfile.lock",
    "go.sum",
    "uv.lock",
}
_DROPPED_SUFFIXES = (".lock", ".min.js", ".min.css", ".map", ".snap")
_DROPPED_DIRS = {"dist", "build", "node_modules", "__pycache__", "vendor"}


class GitError(Exception):
    pass


def _git_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        {
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_PAGER": "cat",
            "GIT_OPTIONAL_LOCKS": "0",
            "GIT_EXTERNAL_DIFF": "",
            "LC_ALL": "C",
        }
    )
    return env


async def run_git(args: Sequence[str], cwd: Path) -> str:
    """Run one git command (no shell) and return its capped stdout."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *_GIT_PREFIX,
            *args,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=_git_env(),
            start_new_session=True,
        )
    except OSError as exc:
        raise GitError(f"Could not start git: {exc}") from exc
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=GIT_TIMEOUT)
    except TimeoutError:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await proc.wait()
        raise GitError(f"git timed out after {GIT_TIMEOUT:.0f}s") from None
    if proc.returncode != 0:
        message = err.decode("utf-8", errors="replace").strip()[:500]
        raise GitError(message or f"git exited with code {proc.returncode}")
    text = out.decode("utf-8", errors="replace")
    if len(text) > MAX_GIT_OUTPUT:
        text = text[:MAX_GIT_OUTPUT] + "\n[truncated]"
    return text


def _is_dropped(path: str) -> bool:
    pure = PurePosixPath(path)
    name = pure.name.lower()
    if name in _DROPPED_NAMES or name.endswith(_DROPPED_SUFFIXES):
        return True
    return any(part in _DROPPED_DIRS for part in pure.parts[:-1])


_HEADER_RE = re.compile(r"^diff --git a/(.+) b/(.+)$")


def split_diff(diff: str) -> list[tuple[str, str]]:
    """Split a unified diff into (path, text) blocks, one per file."""
    blocks: list[tuple[str, list[str]]] = []
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            match = _HEADER_RE.match(line)
            blocks.append((match.group(2) if match else "", [line]))
        elif blocks:
            blocks[-1][1].append(line)
    return [(path, "\n".join(lines)) for path, lines in blocks]


def _cap_hunks(block: str, cap: int = HUNK_LINE_CAP) -> str:
    out: list[str] = []
    in_hunk = False
    count = 0
    skipped = 0

    def flush() -> None:
        nonlocal skipped
        if skipped:
            out.append(f"[... {skipped} more lines in this hunk]")
            skipped = 0

    for line in block.splitlines():
        if line.startswith("@@"):
            flush()
            in_hunk, count = True, 0
            out.append(line)
            continue
        if in_hunk:
            count += 1
            if count > cap:
                skipped += 1
                continue
        out.append(line)
    flush()
    return "\n".join(out)


def compress_diff(
    diff: str, *, budget: int = DIFF_CHAR_BUDGET
) -> tuple[str, list[str]]:
    """Shrink a diff for the model. Returns (text, names of dropped files)."""
    kept: list[str] = []
    dropped: list[str] = []
    for path, block in split_diff(diff):
        if not path or is_sensitive_path(path) or _is_dropped(path):
            dropped.append(path or "(unparsable)")
            continue
        kept.append(_cap_hunks(block))
    text = redact_secrets("\n".join(kept))
    if len(text) > budget:
        text = text[:budget] + "\n[diff cut to fit the model]"
    return text, dropped


def _render_compressed(text: str, dropped: list[str]) -> str:
    if dropped:
        text += "\n[left out: " + ", ".join(dropped[:30]) + "]"
    return text


def _resolve_repo(raw: str, allowed_roots: Sequence[Path]) -> Path:
    repo = validate_path(raw, allowed_roots)
    if not repo.is_dir():
        raise PathAccessError(f"Not a folder: {repo}")
    return repo


class _RepoArgs(BaseModel):
    repo: str = "."


class GitStatusTool(Tool[_RepoArgs]):
    name = "git_status"
    description = "Show the short git status of a repository folder."
    args_model = _RepoArgs
    risk = Risk.READ

    def __init__(self, allowed_roots: Sequence[Path]) -> None:
        self._roots = list(allowed_roots)

    async def run(self, args: _RepoArgs) -> ToolResult:
        try:
            repo = _resolve_repo(args.repo, self._roots)
            out = await run_git(["status", "--short", "--branch", "--", "."], repo)
        except (PathAccessError, GitError) as exc:
            return ToolResult(ok=False, error=str(exc))
        # With nothing to list git prints only the branch line, which a small model
        # cannot tell apart from an answer it did not get.
        if all(line.startswith("## ") for line in out.splitlines()):
            out += "Working tree clean: no uncommitted changes in this folder.\n"
        return ToolResult(ok=True, output=redact_secrets(out))


class GitDiffArgs(BaseModel):
    repo: str = "."
    staged: bool = False


async def _read_diff(repo: Path, staged: bool) -> str:
    # Fixed prefixes: users may have diff.mnemonicPrefix or noprefix set.
    args = [
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "--no-color",
        "--src-prefix=a/",
        "--dst-prefix=b/",
    ]
    if staged:
        args.append("--cached")
    return await run_git([*args, "--", "."], repo)


def _visible_diff(diff: str) -> str:
    # Whole-file blocks for secret files are dropped before anything else.
    return "\n".join(b for p, b in split_diff(diff) if p and not is_sensitive_path(p))


class GitDiffTool(Tool[GitDiffArgs]):
    name = "git_diff"
    description = "Show unstaged (or staged) changes. Secret files are left out."
    args_model = GitDiffArgs
    risk = Risk.READ

    def __init__(self, allowed_roots: Sequence[Path]) -> None:
        self._roots = list(allowed_roots)

    async def run(self, args: GitDiffArgs) -> ToolResult:
        try:
            repo = _resolve_repo(args.repo, self._roots)
            diff = await _read_diff(repo, args.staged)
        except (PathAccessError, GitError) as exc:
            return ToolResult(ok=False, error=str(exc))
        text = redact_secrets(_visible_diff(diff))
        empty = (
            "No staged changes."
            if args.staged
            else "No unstaged changes. (staged=true shows changes already added.)"
        )
        return ToolResult(ok=True, output=text or empty)


class GitLogArgs(BaseModel):
    repo: str = "."
    limit: int = Field(default=10, gt=0, le=100)
    oneline: bool = True


class GitLogTool(Tool[GitLogArgs]):
    name = "git_log"
    description = "Show recent commits."
    args_model = GitLogArgs
    risk = Risk.READ

    def __init__(self, allowed_roots: Sequence[Path]) -> None:
        self._roots = list(allowed_roots)

    async def run(self, args: GitLogArgs) -> ToolResult:
        fmt = "%h %s" if args.oneline else "%h %an %ad%n    %s%n"
        try:
            repo = _resolve_repo(args.repo, self._roots)
            out = await run_git(
                [
                    "log",
                    f"-n{args.limit}",
                    f"--format={fmt}",
                    "--date=short",
                    "--",
                    ".",
                ],
                repo,
            )
        except (PathAccessError, GitError) as exc:
            return ToolResult(ok=False, error=str(exc))
        return ToolResult(ok=True, output=redact_secrets(out) or "No commits yet.")


_COMMIT_INSTRUCTION = (
    "Write ONE git commit message for the diff below: a subject line of at most "
    "72 characters in the imperative mood, then an optional short body. Match the "
    "style of these recent subjects:\n{examples}\nReply with the message only."
)


async def _recent_subjects(repo: Path) -> list[str]:
    try:
        out = await run_git(["log", "-n10", "--format=%s", "--", "."], repo)
    except GitError:
        return []
    return [redact_secrets(line)[:100] for line in out.splitlines() if line.strip()]


async def _diff_for_model(
    repo: Path, staged: bool | None
) -> tuple[str, list[str], bool]:
    """Return (compressed diff, dropped files, staged flag actually used)."""
    use_staged = staged
    if use_staged is None:
        use_staged = bool((await _read_diff(repo, True)).strip())
    diff = await _read_diff(repo, use_staged)
    text, dropped = compress_diff(diff)
    return text, dropped, use_staged


class CommitMessageArgs(BaseModel):
    repo: str = "."
    staged: bool | None = None


class CommitMessageTool(Tool[CommitMessageArgs]):
    name = "commit_message"
    description = (
        "Draft a commit message for the current changes. It only writes text; "
        "nothing is committed."
    )
    args_model = CommitMessageArgs
    risk = Risk.DRAFT

    def __init__(self, llm: ChatClient, allowed_roots: Sequence[Path]) -> None:
        self._llm = llm
        self._roots = list(allowed_roots)

    async def run(self, args: CommitMessageArgs) -> ToolResult:
        try:
            repo = _resolve_repo(args.repo, self._roots)
            text, dropped, _ = await _diff_for_model(repo, args.staged)
            subjects = await _recent_subjects(repo)
            if not text.strip():
                return ToolResult(ok=False, error="There are no changes to describe")
            examples = "\n".join(f"- {s}" for s in subjects) or "- (none yet)"
            reply = await ask_about_data(
                self._llm,
                _COMMIT_INSTRUCTION.format(examples=examples),
                _render_compressed(text, dropped),
                label="git_diff",
            )
        except (PathAccessError, GitError) as exc:
            return ToolResult(ok=False, error=str(exc))
        except LLMError as exc:
            return ToolResult(ok=False, error=f"The model failed: {exc}")
        return ToolResult(ok=True, output=reply)


class ExplainDiffArgs(BaseModel):
    repo: str = "."
    staged: bool = False


class ExplainDiffTool(Tool[ExplainDiffArgs]):
    name = "explain_diff"
    description = "Explain in plain words what the current changes do."
    args_model = ExplainDiffArgs
    risk = Risk.DRAFT

    def __init__(self, llm: ChatClient, allowed_roots: Sequence[Path]) -> None:
        self._llm = llm
        self._roots = list(allowed_roots)

    async def run(self, args: ExplainDiffArgs) -> ToolResult:
        try:
            repo = _resolve_repo(args.repo, self._roots)
            text, dropped, _ = await _diff_for_model(repo, args.staged)
            if not text.strip():
                return ToolResult(ok=False, error="There are no changes to explain")
            reply = await ask_about_data(
                self._llm,
                "Explain what this diff changes and why it might matter, "
                "in a few bullets. Mention anything risky.",
                _render_compressed(text, dropped),
                label="git_diff",
            )
        except (PathAccessError, GitError) as exc:
            return ToolResult(ok=False, error=str(exc))
        except LLMError as exc:
            return ToolResult(ok=False, error=f"The model failed: {exc}")
        return ToolResult(ok=True, output=reply)


async def _base_ref(repo: Path) -> str:
    for ref in ("main", "master", "origin/main", "origin/master"):
        try:
            await run_git(
                ["rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"], repo
            )
            return ref
        except GitError:
            continue
    raise GitError("Could not find a main or master branch to compare against")


class BranchSummaryArgs(BaseModel):
    repo: str = "."


class BranchSummaryTool(Tool[BranchSummaryArgs]):
    name = "branch_summary"
    description = "Summarize the commits on this branch since it left main."
    args_model = BranchSummaryArgs
    risk = Risk.DRAFT

    def __init__(self, llm: ChatClient, allowed_roots: Sequence[Path]) -> None:
        self._llm = llm
        self._roots = list(allowed_roots)

    async def run(self, args: BranchSummaryArgs) -> ToolResult:
        try:
            repo = _resolve_repo(args.repo, self._roots)
            base = await _base_ref(repo)
            merge_base = (await run_git(["merge-base", "HEAD", base], repo)).strip()
            commits = await run_git(
                ["log", "--format=%h %s", f"{merge_base}..HEAD", "--", "."], repo
            )
            stat = await run_git(
                [
                    "diff",
                    "--no-ext-diff",
                    "--no-textconv",
                    "--stat",
                    merge_base,
                    "--",
                    ".",
                ],
                repo,
            )
            if not commits.strip():
                return ToolResult(ok=True, output=f"No commits ahead of {base}.")
            data = f"Commits since {base}:\n{commits}\nFiles changed:\n{stat}"
            reply = await ask_about_data(
                self._llm,
                "Summarize the work on this branch for a pull request description: "
                "what changed and why, in a short paragraph and a few bullets.",
                data,
                label="git_log",
            )
        except (PathAccessError, GitError) as exc:
            return ToolResult(ok=False, error=str(exc))
        except LLMError as exc:
            return ToolResult(ok=False, error=f"The model failed: {exc}")
        return ToolResult(ok=True, output=reply)
