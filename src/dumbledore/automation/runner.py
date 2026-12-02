from __future__ import annotations

import hashlib
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from dumbledore.agent.loop import ChatClient, run_agent
from dumbledore.assembly import build_registry
from dumbledore.automation.brief import build_brief, headline
from dumbledore.automation.schedule import Schedule
from dumbledore.automation.store import AutomationStore, Rule, safe_text
from dumbledore.config import Settings
from dumbledore.reminders.notify import send_notification
from dumbledore.tools.base import Risk
from dumbledore.tools.git import GitError, run_git
from dumbledore.tools.logs import analyze_lines, render_analysis
from dumbledore.tools.paths import PathAccessError, validate_path

MAX_LOG_READ = 1_000_000
ASK_STEPS = 8

Notifier = Callable[[str, str], bool]
LlmFactory = Callable[[], AbstractAsyncContextManager[ChatClient]]


@dataclass
class RunResult:
    rule: str
    status: str
    posted: bool = False


class Automator:
    """Runs the automations that are due. Everything here is read-only: it looks, it
    summarises, it tells you. Nothing it does changes your files or runs commands."""

    def __init__(
        self,
        settings: Settings,
        store: AutomationStore,
        *,
        notify: Notifier = send_notification,
        llm_factory: LlmFactory | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now().astimezone(),
    ) -> None:
        self._settings = settings
        self._store = store
        self._notify = notify
        self._llm_factory = llm_factory
        self._clock = clock

    def _tell(self, rule: str, title: str, body: str) -> None:
        self._store.post(rule, title, body)
        self._notify(
            safe_text(title, 80), safe_text(body.splitlines()[0] if body else "", 200)
        )

    async def run_due(self) -> list[RunResult]:
        now = self._clock()
        results: list[RunResult] = []
        for rule in self._store.rules():
            if not rule.enabled:
                continue
            last = (
                datetime.fromtimestamp(rule.last_run).astimezone()
                if rule.last_run
                else None
            )
            created = datetime.fromtimestamp(rule.created_at).astimezone()
            if Schedule.parse(rule.schedule).is_due(last, now, created):
                results.append(await self.run_rule(rule))
        return results

    async def run_rule(self, rule: Rule) -> RunResult:
        handler = {
            "brief": self._brief,
            "watch_log": self._watch_log,
            "watch_git": self._watch_git,
            "ask": self._ask,
        }[rule.kind]
        try:
            status, cursor, posted = await handler(rule)
        except Exception as exc:  # noqa: BLE001 - one broken rule must not stop the others
            message = f"{type(exc).__name__}: {exc}"
            if not (rule.last_status or "").startswith("error"):
                self._store.post(rule.name, f"Automation {rule.name} failed", message)
            self._store.record_run(
                rule.name, f"error: {message}", now=self._clock().timestamp()
            )
            return RunResult(rule.name, f"error: {message}")
        self._store.record_run(rule.name, status, cursor, now=self._clock().timestamp())
        return RunResult(rule.name, status, posted)

    # --- the four kinds --------------------------------------------------------------

    async def _brief(self, rule: Rule) -> tuple[str, dict[str, Any], bool]:
        text = await build_brief(self._settings, now=self._clock())
        self._store.post(rule.name, "Morning brief", text)
        self._notify("Dumbledore", headline(text))
        return "ok", rule.cursor, True

    async def _watch_log(self, rule: Rule) -> tuple[str, dict[str, Any], bool]:
        path = validate_path(rule.params["path"], self._settings.allowed_roots)
        if not path.is_file():
            return "waiting: the file does not exist yet", rule.cursor, False
        size = path.stat().st_size
        offset = rule.cursor.get("offset")
        if offset is None:
            return (
                "baseline set (older lines are not reported)",
                {"offset": size},
                False,
            )
        if size < offset:
            offset = 0  # the log was rotated or truncated
        if size == offset:
            return "no new lines", {"offset": size}, False
        with path.open("rb") as handle:
            handle.seek(offset)
            chunk = handle.read(MAX_LOG_READ)
        new_offset = offset + len(chunk)
        lines = chunk.decode("utf-8", errors="replace").splitlines()
        analysis = analyze_lines(lines)
        errors = analysis.with_level("error")
        if not errors:
            return f"{len(lines)} new line(s), no errors", {"offset": new_offset}, False
        count = sum(c.count for c in errors)
        self._tell(
            rule.name,
            f"{count} new error line(s) in {path.name}",
            render_analysis(analysis),
        )
        return f"{count} new error line(s)", {"offset": new_offset}, True

    async def _watch_git(self, rule: Rule) -> tuple[str, dict[str, Any], bool]:
        repo = validate_path(rule.params["repo"], self._settings.allowed_roots)
        status = await run_git(["status", "--porcelain", "--", "."], repo)
        changed = [ln for ln in status.splitlines() if ln.strip()]
        try:
            ahead = int(
                (await run_git(["rev-list", "--count", "@{u}..HEAD"], repo)).strip()
                or 0
            )
        except (GitError, ValueError):
            ahead = 0  # no upstream branch to compare with
        signature = hashlib.sha256(f"{status}|{ahead}".encode()).hexdigest()[:16]
        if signature == rule.cursor.get("signature"):
            return "unchanged since the last report", rule.cursor, False
        cursor = {"signature": signature}
        if not changed and not ahead:
            return "clean", cursor, False
        parts = []
        if changed:
            parts.append(f"{len(changed)} uncommitted file(s)")
        if ahead:
            parts.append(f"{ahead} commit(s) not pushed")
        self._tell(
            rule.name,
            f"{repo.name}: " + ", ".join(parts),
            "\n".join(changed[:20]) or "Nothing to push but commits.",
        )
        return ", ".join(parts), cursor, True

    async def _ask(self, rule: Rule) -> tuple[str, dict[str, Any], bool]:
        if self._llm_factory is None:
            raise RuntimeError("No model is configured for scheduled questions")
        async with self._llm_factory() as llm:
            registry, _ = build_registry(self._settings, llm, restricted=True)
            # Read-only: scheduled questions can look and draft, never change anything.
            registry = registry.filtered(lambda t: t.risk in {Risk.READ, Risk.DRAFT})

            async def deny(tool: Any, args: Any) -> bool:
                return False

            result = await run_agent(
                str(rule.params["prompt"]),
                llm=llm,
                registry=registry,
                approve=deny,
                max_steps=ASK_STEPS,
            )
        if not result.ok:
            raise RuntimeError(result.error or "the request failed")
        suffix = "\n(partial: ran out of steps)" if result.partial else ""
        self._tell(rule.name, f"{rule.name}", result.answer + suffix)
        return "ok", rule.cursor, True


async def check_paths(settings: Settings, kind: str, params: dict[str, Any]) -> None:
    """Fail early, when the rule is created, if its folder or file is not allowed."""
    key = "path" if kind == "watch_log" else "repo" if kind == "watch_git" else None
    if key is None:
        return
    try:
        validate_path(params[key], settings.allowed_roots)
    except PathAccessError as exc:
        raise ValueError(str(exc)) from exc
