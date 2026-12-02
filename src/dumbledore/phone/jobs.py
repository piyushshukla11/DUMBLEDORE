from __future__ import annotations

import asyncio
import secrets
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from dumbledore.agent.loop import AgentResult, ToolCallEvent
from dumbledore.safety.display import clean
from dumbledore.safety.redaction import redact_secrets
from dumbledore.tools.base import Tool

APPROVAL_TIMEOUT = 120.0
MAX_JOBS_KEPT = 20
MAX_RUNNING = 2
ARGS_TEXT_CHARS = 1000

Approve = Callable[[Tool[Any], BaseModel], Awaitable[bool]]
Runner = Callable[
    [str, Approve, Callable[[ToolCallEvent], None]], Awaitable[AgentResult]
]


class Busy(Exception):
    pass


def _show(value: Any) -> str:
    text = (
        ", ".join(f"{k}={v!r}" for k, v in value.items())
        if isinstance(value, dict)
        else str(value)
    )
    return clean(redact_secrets(text))[:ARGS_TEXT_CHARS]


@dataclass
class Job:
    id: str
    device_id: int
    question: str
    status: str = "running"  # running | waiting_approval | done | error | cancelled
    answer: str = ""
    error: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    plan: list[str] = field(default_factory=list)
    partial: bool = False
    pending: dict[str, Any] | None = None
    created: float = field(default_factory=time.time)
    _decision: asyncio.Future[bool] | None = field(default=None, repr=False)
    _task: asyncio.Task[None] | None = field(default=None, repr=False)

    def view(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "status": self.status,
            "answer": self.answer,
            "error": self.error,
            "events": self.events,
            "plan": self.plan,
            "partial": self.partial,
            "pending_approval": self.pending,
        }


class JobManager:
    def __init__(
        self, runner: Runner, *, approval_timeout: float = APPROVAL_TIMEOUT
    ) -> None:
        self._runner = runner
        self._timeout = approval_timeout
        self._jobs: dict[str, Job] = {}

    def _running(self) -> int:
        return sum(
            j.status in {"running", "waiting_approval"} for j in self._jobs.values()
        )

    def submit(self, question: str, device_id: int) -> Job:
        if self._running() >= MAX_RUNNING:
            raise Busy("The assistant is busy with other requests")
        job = Job(id=secrets.token_urlsafe(9), device_id=device_id, question=question)
        self._jobs[job.id] = job
        while len(self._jobs) > MAX_JOBS_KEPT:
            oldest = min(
                (
                    j
                    for j in self._jobs.values()
                    if j.status not in {"running", "waiting_approval"}
                ),
                key=lambda j: j.created,
                default=None,
            )
            if oldest is None:
                break
            del self._jobs[oldest.id]
        job._task = asyncio.get_running_loop().create_task(self._run(job))
        return job

    def get(self, job_id: str, device_id: int) -> Job | None:
        job = self._jobs.get(job_id)
        return job if job is not None and job.device_id == device_id else None

    async def _run(self, job: Job) -> None:
        async def approve(tool: Tool[Any], args: BaseModel) -> bool:
            approval_id = secrets.token_urlsafe(6)
            job.pending = {
                "id": approval_id,
                "tool": clean(tool.name),
                "risk": tool.risk.value,
                "arguments": _show(args.model_dump()),
                "warning": clean(tool.warning(args) or "")[:500] or None,
            }
            job.status = "waiting_approval"
            loop = asyncio.get_running_loop()
            job._decision = loop.create_future()
            try:
                return await asyncio.wait_for(job._decision, self._timeout)
            except TimeoutError:
                return False  # no answer means no
            finally:
                job.pending = None
                job._decision = None
                if job.status == "waiting_approval":
                    job.status = "running"

        def on_event(event: ToolCallEvent) -> None:
            result = event.result
            job.events.append(
                {
                    "tool": clean(event.tool),
                    "decision": event.decision.value,
                    "approved": event.approved,
                    "ok": bool(result and result.ok),
                    "summary": _show((result.error or result.output) if result else "")[
                        :200
                    ],
                }
            )

        def on_plan(items: list[str]) -> None:
            job.plan = [clean(item)[:200] for item in items[:8]]

        try:
            result = await self._runner(job.question, approve, on_event, on_plan)
        except asyncio.CancelledError:
            job.status = "cancelled"
            raise
        except Exception as exc:  # noqa: BLE001 - report any failure to the phone, never crash the server
            job.status, job.error = "error", clean(f"{type(exc).__name__}: {exc}")[:300]
            return
        job.plan = [clean(item)[:200] for item in result.plan[:8]] or job.plan
        job.partial = result.partial
        if result.ok:
            job.status, job.answer = "done", clean(result.answer)
        else:
            job.status, job.error = (
                "error",
                clean(result.error or "The request failed")[:300],
            )

    def decide(
        self, job_id: str, device_id: int, approval_id: str, approved: bool
    ) -> bool:
        job = self.get(job_id, device_id)
        if job is None or job.pending is None or job._decision is None:
            return False
        if not secrets.compare_digest(job.pending["id"], approval_id):
            return False
        if not job._decision.done():
            job._decision.set_result(approved)
        return True

    def cancel(self, job_id: str, device_id: int) -> bool:
        job = self.get(job_id, device_id)
        if job is None or job._task is None or job._task.done():
            return False
        job._task.cancel()
        job.status = "cancelled"
        return True
