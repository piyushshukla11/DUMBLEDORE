from __future__ import annotations

from collections import Counter
from datetime import datetime

from dumbledore.automation.store import AutomationStore
from dumbledore.config import Settings
from dumbledore.store.action_log import ActionLog
from dumbledore.store.commitments import CommitmentStore
from dumbledore.tools.git import GitError, run_git
from dumbledore.tools.paths import PathAccessError, validate_path
from dumbledore.tools.reminders import format_due


async def _repo_line(settings: Settings) -> str | None:
    if not settings.allowed_roots:
        return None
    try:
        repo = validate_path(settings.allowed_roots[0], settings.allowed_roots)
        branch = (await run_git(["rev-parse", "--abbrev-ref", "HEAD"], repo)).strip()
        changed = len(
            [
                ln
                for ln in (
                    await run_git(["status", "--porcelain", "--", "."], repo)
                ).splitlines()
                if ln
            ]
        )
    except (GitError, PathAccessError, OSError):
        return None
    state = f"{changed} uncommitted file(s)" if changed else "clean"
    return f"{repo.name}: on {branch}, {state}"


async def build_brief(settings: Settings, *, now: datetime | None = None) -> str:
    """A plain summary of your day from what is stored locally. No model needed."""
    moment = now or datetime.now().astimezone()
    stamp = moment.timestamp()
    lines = [f"Brief for {moment.strftime('%A %d %B')}", ""]

    open_items = CommitmentStore(settings.data_dir).list()
    overdue = [i for i in open_items if i.due_ts is not None and i.due_ts < stamp]
    soon = [
        i
        for i in open_items
        if i.due_ts is not None and stamp <= i.due_ts < stamp + 86_400
    ]
    undated = [i for i in open_items if i.due_ts is None]
    lines.append("Reminders")
    if not (overdue or soon or undated):
        lines.append("  Nothing open.")
    for item in overdue:
        lines.append(f"  OVERDUE {format_due(item.due_ts)}: {item.text}")
    for item in soon:
        lines.append(f"  today/tomorrow {format_due(item.due_ts)}: {item.text}")
    if undated:
        lines.append(f"  {len(undated)} without a date")

    repo = await _repo_line(settings)
    if repo:
        lines += ["", "Project", f"  {repo}"]

    recent = ActionLog(settings.data_dir).list(since_ts=stamp - 86_400, limit=200)
    ran = [r for r in recent if r.approved and r.tool != "undo"]
    lines += ["", "What I did in the last 24 hours"]
    if not ran:
        lines.append("  Nothing.")
    else:
        for tool, count in Counter(r.tool for r in ran).most_common(6):
            lines.append(f"  {tool} x{count}")
        undoable = [r for r in ran if r.undo_json and not r.undone_at]
        if undoable:
            lines.append(
                f"  {len(undoable)} change(s) can still be undone (dumbledore log)"
            )

    unread = len(AutomationStore(settings.data_dir).inbox(unread_only=True))
    if unread:
        lines += ["", f"Inbox: {unread} unread (dumbledore inbox list)"]
    return "\n".join(lines)


def headline(brief: str) -> str:
    """One line for a notification."""
    overdue = brief.count("OVERDUE")
    soon = brief.count("today/tomorrow")
    parts = []
    if overdue:
        parts.append(f"{overdue} overdue")
    if soon:
        parts.append(f"{soon} due soon")
    return "Your day: " + (", ".join(parts) if parts else "nothing urgent")
