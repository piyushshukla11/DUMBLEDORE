from __future__ import annotations

from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from dumbledore.reminders.parse import parse_when
from dumbledore.store.commitments import CommitmentStore
from dumbledore.tools.base import Risk, Tool, ToolResult


def format_due(ts: float | None) -> str:
    if ts is None:
        return "no date"
    return datetime.fromtimestamp(ts).astimezone().strftime("%a %d %b %H:%M")


class AddReminderArgs(BaseModel):
    text: str = Field(..., min_length=1, max_length=500)
    when: str | None = Field(
        default=None, max_length=80, description="e.g. 'tomorrow at 5pm'"
    )


class AddReminderTool(Tool[AddReminderArgs]):
    name = "add_reminder"
    description = "Save a reminder or commitment, optionally with a time."
    args_model = AddReminderArgs
    risk = Risk.WRITE

    def __init__(self, data_dir: Path) -> None:
        self._data_dir = data_dir

    async def run(self, args: AddReminderArgs) -> ToolResult:
        due_ts = None
        if args.when:
            due = parse_when(args.when)
            if due is None:
                return ToolResult(
                    ok=False, error=f"I could not read {args.when!r} as a future time"
                )
            due_ts = due.timestamp()
        store = CommitmentStore(self._data_dir)
        item_id, created = store.add(args.text, due_ts, source="agent")
        note = "Saved" if created else "Already saved"
        return ToolResult(
            ok=True, output=f"{note} reminder #{item_id} ({format_due(due_ts)})"
        )


class ListRemindersArgs(BaseModel):
    include_closed: bool = False


class ListRemindersTool(Tool[ListRemindersArgs]):
    name = "list_reminders"
    description = "List open reminders and commitments."
    args_model = ListRemindersArgs
    risk = Risk.READ

    def __init__(self, data_dir: Path) -> None:
        self._data_dir = data_dir

    async def run(self, args: ListRemindersArgs) -> ToolResult:
        items = CommitmentStore(self._data_dir).list(include_closed=args.include_closed)
        if not items:
            return ToolResult(ok=True, output="No reminders.")
        lines = [
            f"#{i.id} [{i.status}] {format_due(i.due_ts)}: {i.text}" for i in items
        ]
        return ToolResult(ok=True, output="\n".join(lines))
