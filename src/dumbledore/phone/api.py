from __future__ import annotations

import time
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from dumbledore import __version__
from dumbledore.automation.brief import build_brief
from dumbledore.automation.store import AutomationStore
from dumbledore.config import Settings
from dumbledore.phone.jobs import Busy, JobManager
from dumbledore.phone.pairing import Device, PairingError, PhoneState
from dumbledore.reminders.parse import parse_when
from dumbledore.safety.display import clean
from dumbledore.store.commitments import CommitmentStore
from dumbledore.store.memory import MemoryStore

PROTOCOL = "1.1"
MAX_BODY = 16_384
MAX_QUESTION = 2_000
REQUESTS_PER_MINUTE = 120
PAIR_ATTEMPTS_PER_MINUTE = 10

Handler = Callable[[Request, Device], Awaitable[JSONResponse]]


def _json(data: Any, status: int = 200) -> JSONResponse:
    return JSONResponse(
        data,
        status_code=status,
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


def _error(message: str, status: int) -> JSONResponse:
    return _json({"error": message}, status)


async def _body(request: Request) -> dict[str, Any] | JSONResponse:
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_BODY:
        return _error("Request body is too large", 413)
    raw = b""
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > MAX_BODY:
            return _error("Request body is too large", 413)
    if not raw:
        return {}
    try:
        import json

        data = json.loads(raw)
    except ValueError:
        return _error("Body must be JSON", 400)
    return data if isinstance(data, dict) else _error("Body must be a JSON object", 400)


class _Limiter:
    def __init__(self, limit: int, window: float = 60.0) -> None:
        self._limit, self._window = limit, window
        self._hits: dict[object, deque[float]] = defaultdict(deque)

    def allow(self, key: object, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        hits = self._hits[key]
        while hits and now - hits[0] > self._window:
            hits.popleft()
        if len(hits) >= self._limit:
            return False
        hits.append(now)
        return True


def _item(item: Any) -> dict[str, Any]:
    return {
        "id": item.id,
        "text": clean(item.text),
        "due_ts": item.due_ts,
        "status": item.status,
    }


def build_app(
    phone: PhoneState,
    jobs: JobManager,
    data_dir: Any,
    *,
    server_name: str = "Dumbledore",
    model: str = "",
    settings: Settings | None = None,
) -> Starlette:
    limiter = _Limiter(REQUESTS_PER_MINUTE)
    pair_limiter = _Limiter(PAIR_ATTEMPTS_PER_MINUTE)

    def store() -> CommitmentStore:
        return CommitmentStore(data_dir)

    def protected(handler: Handler):
        async def wrapper(request: Request) -> JSONResponse:
            header = request.headers.get("authorization", "")
            scheme, _, token = header.partition(" ")
            device = (
                phone.authenticate(token.strip())
                if scheme.lower() == "bearer"
                else None
            )
            if device is None:
                return _error("Not signed in", 401)
            if not limiter.allow(device.id):
                return _error("Slow down", 429)
            return await handler(request, device)

        return wrapper

    async def pair(request: Request) -> JSONResponse:
        client = request.client.host if request.client else "?"
        if not pair_limiter.allow(client):
            return _error("Slow down", 429)
        body = await _body(request)
        if isinstance(body, JSONResponse):
            return body
        code, name = body.get("code"), body.get("device_name", "phone")
        if not isinstance(code, str) or not isinstance(name, str):
            return _error("code and device_name must be text", 400)
        try:
            device, token = phone.redeem(code, name)
        except PairingError as exc:
            return _error(str(exc), 403)
        return _json(
            {
                "token": token,
                "device_id": device.id,
                "server": {"name": server_name, "version": __version__, "model": model},
            }
        )

    async def status(request: Request, device: Device) -> JSONResponse:
        return _json(
            {
                "name": server_name,
                "version": __version__,
                "model": model,
                "device": device.name,
                "protocol": PROTOCOL,
            }
        )

    def automation() -> AutomationStore:
        return AutomationStore(data_dir)

    def inbox_item(item: Any) -> dict[str, Any]:
        return {
            "id": item.id,
            "ts": item.ts,
            "rule": clean(item.rule),
            "title": clean(item.title),
            "body": clean(item.body),
            "read": item.is_read,
        }

    async def inbox(request: Request, device: Device) -> JSONResponse:
        unread = request.query_params.get("unread") == "1"
        items = automation().inbox(unread_only=unread, limit=50)
        return _json({"items": [inbox_item(i) for i in items]})

    async def inbox_read(request: Request, device: Device) -> JSONResponse:
        raw = request.path_params["item_id"]
        if not raw.isdigit():
            return _error("Bad item id", 400)
        item = automation().read(int(raw))
        return _json(inbox_item(item)) if item else _error("No such item", 404)

    async def brief(request: Request, device: Device) -> JSONResponse:
        if settings is None:
            return _error("The daily brief is not available on this server", 404)
        return _json({"brief": clean(await build_brief(settings))})

    async def memory(request: Request, device: Device) -> JSONResponse:
        # Read-only: saving a note stays something you do on the computer.
        notes = MemoryStore(data_dir).list(limit=100)
        return _json(
            {
                "notes": [
                    {
                        "id": n.id,
                        "kind": n.kind,
                        "text": clean(n.text),
                        "pinned": n.pinned,
                    }
                    for n in notes
                ]
            }
        )

    async def ask(request: Request, device: Device) -> JSONResponse:
        body = await _body(request)
        if isinstance(body, JSONResponse):
            return body
        question = body.get("question")
        if not isinstance(question, str) or not question.strip():
            return _error("question is required", 400)
        if len(question) > MAX_QUESTION:
            return _error(f"question is longer than {MAX_QUESTION} characters", 400)
        try:
            job = jobs.submit(question.strip(), device.id)
        except Busy as exc:
            return _error(str(exc), 429)
        return _json({"job_id": job.id}, 202)

    async def job_view(request: Request, device: Device) -> JSONResponse:
        job = jobs.get(request.path_params["job_id"], device.id)
        return _json(job.view()) if job else _error("No such job", 404)

    async def job_approval(request: Request, device: Device) -> JSONResponse:
        body = await _body(request)
        if isinstance(body, JSONResponse):
            return body
        approval_id, approve = body.get("approval_id"), body.get("approve")
        if not isinstance(approval_id, str) or not isinstance(approve, bool):
            return _error(
                "approval_id (text) and approve (true/false) are required", 400
            )
        ok = jobs.decide(request.path_params["job_id"], device.id, approval_id, approve)
        return (
            _json({"ok": True})
            if ok
            else _error("Nothing is waiting for that answer", 409)
        )

    async def job_cancel(request: Request, device: Device) -> JSONResponse:
        ok = jobs.cancel(request.path_params["job_id"], device.id)
        return _json({"ok": True}) if ok else _error("Cannot cancel that job", 409)

    async def reminders(request: Request, device: Device) -> JSONResponse:
        if request.method == "GET":
            include_closed = request.query_params.get("all") == "1"
            return _json(
                {
                    "reminders": [
                        _item(i) for i in store().list(include_closed=include_closed)
                    ]
                }
            )
        body = await _body(request)
        if isinstance(body, JSONResponse):
            return body
        text, when = body.get("text"), body.get("when")
        if not isinstance(text, str) or not text.strip() or len(text) > 500:
            return _error("text is required (up to 500 characters)", 400)
        due_ts = None
        if when is not None:
            if not isinstance(when, str) or len(when) > 80:
                return _error("when must be short text such as 'tomorrow at 5pm'", 400)
            due = parse_when(when)
            if due is None:
                return _error("I could not read that as a future time", 400)
            due_ts = due.timestamp()
        item_id, created = store().add(text, due_ts, source="phone")
        return _json({"id": item_id, "created": created}, 201 if created else 200)

    async def reminders_due(request: Request, device: Device) -> JSONResponse:
        return _json(
            {
                "due": [
                    _item(i)
                    for i in store().list()
                    if i.due_ts and i.due_ts <= time.time()
                ]
            }
        )

    async def reminder_action(request: Request, device: Device) -> JSONResponse:
        raw = request.path_params["item_id"]
        action = request.path_params["action"]
        if not raw.isdigit():
            return _error("Bad reminder id", 400)
        item_id = int(raw)
        if action == "done":
            ok = store().complete(item_id)
        elif action == "dismiss":
            ok = store().dismiss(item_id)
        elif action == "snooze":
            body = await _body(request)
            if isinstance(body, JSONResponse):
                return body
            until = body.get("until")
            due = (
                parse_when(until)
                if isinstance(until, str) and len(until) <= 80
                else None
            )
            if due is None:
                return _error("until must be a future time such as 'in 1 hour'", 400)
            ok = store().snooze(item_id, due.timestamp())
        else:
            return _error("Unknown action", 404)
        return (
            _json({"ok": True}) if ok else _error("No open reminder with that id", 404)
        )

    routes = [
        Route("/v1/pair", pair, methods=["POST"]),
        Route("/v1/status", protected(status), methods=["GET"]),
        Route("/v1/inbox", protected(inbox), methods=["GET"]),
        Route("/v1/inbox/{item_id}/read", protected(inbox_read), methods=["POST"]),
        Route("/v1/brief", protected(brief), methods=["GET"]),
        Route("/v1/memory", protected(memory), methods=["GET"]),
        Route("/v1/ask", protected(ask), methods=["POST"]),
        Route("/v1/jobs/{job_id}", protected(job_view), methods=["GET"]),
        Route("/v1/jobs/{job_id}/approval", protected(job_approval), methods=["POST"]),
        Route("/v1/jobs/{job_id}/cancel", protected(job_cancel), methods=["POST"]),
        Route("/v1/reminders", protected(reminders), methods=["GET", "POST"]),
        Route("/v1/reminders/due", protected(reminders_due), methods=["GET"]),
        Route(
            "/v1/reminders/{item_id}/{action}",
            protected(reminder_action),
            methods=["POST"],
        ),
    ]

    async def not_found(request: Request, exc: Exception) -> JSONResponse:
        return _error("Not found", 404)

    async def method_not_allowed(request: Request, exc: Exception) -> JSONResponse:
        return _error("Method not allowed", 405)

    async def server_error(request: Request, exc: Exception) -> JSONResponse:
        return _error("Something went wrong", 500)

    return Starlette(
        routes=routes,
        exception_handlers={404: not_found, 405: method_not_allowed, 500: server_error},
    )
