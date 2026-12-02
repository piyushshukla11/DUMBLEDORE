from __future__ import annotations

import asyncio
import os
import re
import signal
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

from dumbledore.agent.loop import ChatClient
from dumbledore.llm_errors import LLMError
from dumbledore.safety.redaction import redact_secrets
from dumbledore.tools.base import Risk, Tool, ToolResult
from dumbledore.tools.paths import PathAccessError, validate_path
from dumbledore.tools.summarize import ask_about_data

MAX_LOG_BYTES = 10_000_000
MAX_LINE_CHARS = 2000
JOURNAL_TIMEOUT = 15.0
MAX_JOURNAL_OUTPUT = 10_000_000
WILDCARD = "<*>"

UNIT_RE = re.compile(r"^[A-Za-z0-9_.@-]+$")
SINCE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 :_.+-]{0,39}$")

_ERROR_RE = re.compile(
    r"\b(error|fatal|critical|crit|panic|exception|traceback|failed|failure|segfault|emerg|alert)\b",
    re.IGNORECASE,
)
_WARN_RE = re.compile(r"\b(warn|warning|deprecated)\b", re.IGNORECASE)

# Order matters: long, specific shapes go before plain numbers.
_MASKS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?"
    ),
    re.compile(r"\b[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}\b"),
    re.compile(r"\b\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\b"),
    re.compile(
        r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
    ),
    re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"),
    re.compile(r"\b0x[0-9a-fA-F]+\b"),
    re.compile(r"\b[0-9a-fA-F]{8,}\b"),
    re.compile(r"(?<![\w<])/(?:[\w.@+-]+/)*[\w.@+-]+"),
    re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])"),
)


def mask_line(line: str) -> str:
    for pattern in _MASKS:
        line = pattern.sub(WILDCARD, line)
    return line


def line_level(line: str) -> str:
    if _ERROR_RE.search(line):
        return "error"
    if _WARN_RE.search(line):
        return "warning"
    return "info"


@dataclass
class Cluster:
    template: list[str]
    first_index: int
    first_line: str
    count: int = 0
    levels: dict[str, int] = field(default_factory=dict)
    samples: list[str] = field(default_factory=list)

    def text(self) -> str:
        return " ".join(self.template)

    def level(self) -> str:
        if self.levels.get("error"):
            return "error"
        if self.levels.get("warning"):
            return "warning"
        return "info"


class _Node:
    __slots__ = ("children", "clusters")

    def __init__(self) -> None:
        self.children: dict[str, _Node] = {}
        self.clusters: list[Cluster] = []


class Drain:
    """Drain log parser: a fixed-depth tree that groups lines into templates.

    Level 1 splits by token count, the next levels by the first tokens, and
    the leaf holds clusters that are compared by token similarity.
    """

    def __init__(
        self,
        depth: int = 4,
        similarity: float = 0.5,
        max_children: int = 100,
    ) -> None:
        self.prefix_len = max(1, depth - 2)
        self.similarity = similarity
        self.max_children = max_children
        self.root = _Node()
        self.clusters: list[Cluster] = []
        self.total = 0

    @staticmethod
    def _has_digit(token: str) -> bool:
        return any(ch.isdigit() for ch in token)

    def _descend(self, tokens: list[str]) -> _Node:
        node = self.root.children.setdefault(str(len(tokens)), _Node())
        for token in tokens[: self.prefix_len]:
            key = WILDCARD if self._has_digit(token) else token
            if key not in node.children and len(node.children) >= self.max_children:
                key = WILDCARD
            node = node.children.setdefault(key, _Node())
        return node

    def _score(self, template: list[str], tokens: list[str]) -> tuple[float, int]:
        same = wild = 0
        for t, tok in zip(template, tokens, strict=True):
            if t == WILDCARD:
                wild += 1
            elif t == tok:
                same += 1
        return same / len(tokens), wild

    def add(self, raw_line: str, index: int) -> Cluster | None:
        line = raw_line.strip()[:MAX_LINE_CHARS]
        if not line:
            return None
        tokens = mask_line(line).split()
        if not tokens:
            return None
        self.total += 1
        node = self._descend(tokens)

        best: Cluster | None = None
        best_key = (-1.0, -1)
        for cluster in node.clusters:
            key = self._score(cluster.template, tokens)
            if key > best_key:
                best, best_key = cluster, key

        if best is not None and best_key[0] >= self.similarity:
            best.template = [
                t if t == tok else WILDCARD
                for t, tok in zip(best.template, tokens, strict=True)
            ]
            cluster = best
        else:
            cluster = Cluster(template=list(tokens), first_index=index, first_line=line)
            node.clusters.append(cluster)
            self.clusters.append(cluster)

        cluster.count += 1
        level = line_level(line)
        cluster.levels[level] = cluster.levels.get(level, 0) + 1
        if len(cluster.samples) < 2:
            cluster.samples.append(line)
        return cluster


@dataclass
class LogAnalysis:
    total_lines: int
    clusters: list[Cluster]
    truncated: bool = False

    def top(self, n: int = 10) -> list[Cluster]:
        return sorted(self.clusters, key=lambda c: (-c.count, c.first_index))[:n]

    def with_level(self, level: str, n: int = 10) -> list[Cluster]:
        hits = [c for c in self.clusters if c.level() == level]
        return sorted(hits, key=lambda c: (-c.count, c.first_index))[:n]

    def first_error(self) -> Cluster | None:
        errors = [c for c in self.clusters if c.level() == "error"]
        return min(errors, key=lambda c: c.first_index, default=None)


def analyze_lines(lines: Iterable[str], *, truncated: bool = False) -> LogAnalysis:
    drain = Drain()
    for index, line in enumerate(lines):
        drain.add(line, index)
    return LogAnalysis(drain.total, drain.clusters, truncated)


def render_analysis(result: LogAnalysis) -> str:
    def fmt(cluster: Cluster) -> str:
        return f"  [{cluster.count}x] {cluster.text()}"

    parts = [f"Lines analyzed: {result.total_lines}, templates: {len(result.clusters)}"]
    if result.truncated:
        parts.append("(input was cut to the size limit)")
    parts.append("Most common templates:")
    parts.extend(fmt(c) for c in result.top())
    for label, level in (
        ("Error templates:", "error"),
        ("Warning templates:", "warning"),
    ):
        hits = result.with_level(level)
        if hits:
            parts.append(label)
            parts.extend(fmt(c) for c in hits)
    first = result.first_error()
    if first is not None:
        parts.append(f"First error seen (line {first.first_index + 1}):")
        parts.append(f"  {first.first_line}")
    sample_pool = [c for c in result.top(5) if c.samples]
    if sample_pool:
        parts.append("Sample lines:")
        parts.extend(f"  {c.samples[0]}" for c in sample_pool)
    return redact_secrets("\n".join(parts))


def read_log_lines(path: str, allowed_roots: Sequence[Path]) -> tuple[list[str], bool]:
    target = validate_path(path, allowed_roots)
    if not target.is_file():
        raise PathAccessError(f"Not a regular file: {target}")
    with target.open("rb") as handle:
        raw = handle.read(MAX_LOG_BYTES + 1)
    truncated = len(raw) > MAX_LOG_BYTES
    text = raw[:MAX_LOG_BYTES].decode("utf-8", errors="replace")
    return text.splitlines(), truncated


class JournalError(Exception):
    pass


def validate_unit(unit: str) -> str:
    if not UNIT_RE.match(unit) or unit.startswith("-"):
        raise JournalError(f"Not a valid systemd unit name: {unit!r}")
    return unit


def validate_since(since: str) -> str:
    if not SINCE_RE.match(since):
        raise JournalError(f"Not a valid time value: {since!r}")
    return since


async def read_journal(
    unit: str, since: str = "1 hour ago", max_lines: int = 2000
) -> tuple[list[str], bool]:
    unit = validate_unit(unit)
    since = validate_since(since)
    max_lines = max(1, min(max_lines, 20_000))
    try:
        proc = await asyncio.create_subprocess_exec(
            "journalctl",
            f"--unit={unit}",
            f"--since={since}",
            "-n",
            str(max_lines),
            "--no-pager",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
    except OSError as exc:
        raise JournalError(f"Could not run journalctl: {exc}") from exc
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=JOURNAL_TIMEOUT)
    except TimeoutError:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await proc.wait()
        raise JournalError("journalctl timed out") from None
    if proc.returncode != 0:
        detail = err.decode("utf-8", errors="replace").strip()[:300]
        raise JournalError(f"journalctl failed: {detail}")
    truncated = len(out) > MAX_JOURNAL_OUTPUT
    text = out[:MAX_JOURNAL_OUTPUT].decode("utf-8", errors="replace")
    return text.splitlines(), truncated


async def explain_analysis(llm: ChatClient, analysis_text: str) -> str:
    return await ask_about_data(
        llm,
        "This is a compact analysis of a log file (templates with counts). "
        "Explain the most likely causes of the errors and what to check first. "
        "Say so if there are no real problems.",
        analysis_text,
        label="log_analysis",
    )


class AnalyzeLogArgs(BaseModel):
    path: str | None = None
    journal_unit: str | None = None
    since: str = "1 hour ago"
    max_lines: int = Field(default=2000, gt=0, le=20_000)

    @model_validator(mode="after")
    def _one_source(self) -> AnalyzeLogArgs:
        if (self.path is None) == (self.journal_unit is None):
            raise ValueError("Give exactly one of path or journal_unit")
        return self


class AnalyzeLogTool(Tool[AnalyzeLogArgs]):
    name = "analyze_log"
    description = (
        "Cluster a log file or a systemd unit's journal into templates and "
        "explain likely causes of the errors."
    )
    args_model = AnalyzeLogArgs
    risk = Risk.READ

    def __init__(self, llm: ChatClient | None, allowed_roots: Sequence[Path]) -> None:
        self._llm = llm
        self._roots = list(allowed_roots)

    async def run(self, args: AnalyzeLogArgs) -> ToolResult:
        try:
            if args.path is not None:
                lines, truncated = read_log_lines(args.path, self._roots)
            else:
                lines, truncated = await read_journal(
                    args.journal_unit or "", args.since, args.max_lines
                )
        except (PathAccessError, JournalError, OSError) as exc:
            return ToolResult(ok=False, error=str(exc))

        text = render_analysis(analyze_lines(lines, truncated=truncated))
        if self._llm is None:
            return ToolResult(ok=True, output=text)
        try:
            explanation = await explain_analysis(self._llm, text)
        except LLMError as exc:
            return ToolResult(ok=True, output=f"{text}\n\n(model unavailable: {exc})")
        return ToolResult(ok=True, output=f"{text}\n\nLikely causes:\n{explanation}")
