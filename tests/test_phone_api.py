from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("starlette")

from starlette.testclient import TestClient

from dumbledore.agent.loop import AgentResult, ToolCallEvent
from dumbledore.agent.policy import Decision
from dumbledore.phone import api as api_module
from dumbledore.phone.api import build_app
from dumbledore.phone.jobs import JobManager
from dumbledore.phone.pairing import PhoneState
from dumbledore.store.commitments import CommitmentStore
from dumbledore.tools.base import Risk, Tool, ToolResult


class FakeArgs:
    def model_dump(self) -> dict[str, Any]:
        return {"path": "/tmp/x\x1b[2J", "token": "ghp_" + "a" * 30}


class FakeTool(Tool):  # type: ignore[type-arg]
    name = "write_file"
    description = "x"
    args_model = ToolResult
    risk = Risk.WRITE

    async def run(self, args):  # pragma: no cover
        return ToolResult(ok=True)

    def warning(self, args) -> str:
        return "careful"


def make_runner(mode: str = "answer", gate: asyncio.Event | None = None):
    async def runner(question: str, approve, on_event, on_plan=None) -> AgentResult:
        if mode == "answer":
            return AgentResult(ok=True, answer=f"you asked: {question}")
        if mode == "approve":
            allowed = await approve(FakeTool(), FakeArgs())
            on_event(
                ToolCallEvent(
                    tool="write_file",
                    args={},
                    risk=Risk.WRITE,
                    decision=Decision.ASK,
                    approved=allowed,
                    result=ToolResult(ok=allowed, output="wrote it")
                    if allowed
                    else None,
                )
            )
            return AgentResult(ok=True, answer="approved" if allowed else "denied")
        if mode == "fail":
            return AgentResult(ok=False, error="model unreachable")
        if mode == "crash":
            raise RuntimeError("boom \x1b[31m")
        if mode == "block":
            assert gate is not None
            await gate.wait()
            return AgentResult(ok=True, answer="late")
        raise AssertionError(mode)

    return runner


@pytest.fixture
def world(tmp_path: Path):
    data = tmp_path / "data"
    phone = PhoneState(data)
    return phone, data


def client_for(world, mode: str = "answer", **kw):
    phone, data = world
    jobs = JobManager(make_runner(mode, kw.pop("gate", None)), **kw)
    app = build_app(phone, jobs, data, model="qwen")
    return TestClient(app), phone


def pair(client: TestClient, phone: PhoneState, name: str = "Pixel") -> dict[str, str]:
    res = client.post("/v1/pair", json={"code": phone.new_code(), "device_name": name})
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['token']}"}


def wait_for(
    client: TestClient, job_id: str, headers, status: str, tries: int = 100
) -> dict:
    for _ in range(tries):
        view = client.get(f"/v1/jobs/{job_id}", headers=headers).json()
        if view["status"] == status:
            return view
        time.sleep(0.02)
    raise AssertionError(f"job never reached {status}: {view}")


def test_everything_but_pairing_needs_a_token(world) -> None:
    client, _ = client_for(world)
    with client:
        for method, path in [
            ("get", "/v1/status"),
            ("post", "/v1/ask"),
            ("get", "/v1/jobs/abc"),
            ("get", "/v1/reminders"),
            ("get", "/v1/reminders/due"),
            ("post", "/v1/reminders/1/done"),
        ]:
            res = getattr(client, method)(path)
            assert res.status_code == 401, (method, path)
        bad = client.get("/v1/status", headers={"Authorization": "Bearer nope"})
        assert bad.status_code == 401
        assert (
            client.get("/v1/status", headers={"Authorization": "Basic abc"}).status_code
            == 401
        )


def test_pairing_flow_and_status(world) -> None:
    client, phone = client_for(world)
    with client:
        headers = pair(client, phone, "Pixel 8")
        data = client.get("/v1/status", headers=headers).json()
        assert data["device"] == "Pixel 8" and data["model"] == "qwen"
        again = client.post("/v1/pair", json={"code": "WRONGCODE1", "device_name": "x"})
        assert again.status_code == 403
        assert client.post("/v1/pair", json={"code": 5}).status_code == 400


def test_revoked_devices_lose_access_immediately(world) -> None:
    client, phone = client_for(world)
    with client:
        headers = pair(client, phone)
        assert client.get("/v1/status", headers=headers).status_code == 200
        phone.revoke(phone.devices()[0].id)
        assert client.get("/v1/status", headers=headers).status_code == 401


def test_pairing_attempts_are_rate_limited(world, monkeypatch) -> None:
    client, _ = client_for(world)
    with client:
        codes = [
            client.post("/v1/pair", json={"code": "X", "device_name": "p"}).status_code
            for _ in range(12)
        ]
    assert 429 in codes and codes[0] == 403


def test_ask_and_poll_a_job(world) -> None:
    client, phone = client_for(world)
    with client:
        headers = pair(client, phone)
        res = client.post(
            "/v1/ask", json={"question": "what time is it?"}, headers=headers
        )
        assert res.status_code == 202
        view = wait_for(client, res.json()["job_id"], headers, "done")
        assert (
            view["answer"] == "you asked: what time is it?"
            and view["pending_approval"] is None
        )


def test_input_validation(world) -> None:
    client, phone = client_for(world)
    with client:
        h = pair(client, phone)
        assert client.post("/v1/ask", json={}, headers=h).status_code == 400
        assert (
            client.post("/v1/ask", json={"question": "  "}, headers=h).status_code
            == 400
        )
        assert (
            client.post("/v1/ask", json={"question": "x" * 2001}, headers=h).status_code
            == 400
        )
        assert client.post("/v1/ask", content=b"not json", headers=h).status_code == 400
        assert client.post("/v1/ask", content=b"[1,2]", headers=h).status_code == 400
        assert (
            client.post("/v1/ask", content=b"x" * 20_000, headers=h).status_code == 413
        )
        assert client.get("/v1/nothing", headers=h).status_code == 404
        assert client.put("/v1/ask", headers=h).status_code == 405


def test_a_job_belongs_to_the_device_that_started_it(world) -> None:
    client, phone = client_for(world)
    with client:
        first = pair(client, phone, "one")
        second = pair(client, phone, "two")
        job = client.post("/v1/ask", json={"question": "hi"}, headers=first).json()[
            "job_id"
        ]
        assert client.get(f"/v1/jobs/{job}", headers=second).status_code == 404
        assert client.get(f"/v1/jobs/{job}", headers=first).status_code == 200
        assert client.post(f"/v1/jobs/{job}/cancel", headers=second).status_code == 409


def test_approval_round_trip_and_redaction(world) -> None:
    client, phone = client_for(world, "approve")
    with client:
        h = pair(client, phone)
        job = client.post("/v1/ask", json={"question": "write"}, headers=h).json()[
            "job_id"
        ]
        view = wait_for(client, job, h, "waiting_approval")
        pending = view["pending_approval"]
        assert pending["tool"] == "write_file" and pending["risk"] == "write"
        assert "ghp_" not in pending["arguments"] and "\x1b" not in pending["arguments"]
        assert "\\x1b[2J" in pending["arguments"] and pending["warning"] == "careful"
        wrong = client.post(
            f"/v1/jobs/{job}/approval",
            json={"approval_id": "nope", "approve": True},
            headers=h,
        )
        assert wrong.status_code == 409
        ok = client.post(
            f"/v1/jobs/{job}/approval",
            json={"approval_id": pending["id"], "approve": True},
            headers=h,
        )
        assert ok.status_code == 200
        done = wait_for(client, job, h, "done")
        assert done["answer"] == "approved" and done["events"][0]["approved"] is True
        assert (
            client.post(
                f"/v1/jobs/{job}/approval",
                json={"approval_id": pending["id"], "approve": True},
                headers=h,
            ).status_code
            == 409
        )


def test_denying_and_not_answering_both_mean_no(world) -> None:
    client, phone = client_for(world, "approve")
    with client:
        h = pair(client, phone)
        job = client.post("/v1/ask", json={"question": "a"}, headers=h).json()["job_id"]
        pending = wait_for(client, job, h, "waiting_approval")["pending_approval"]
        client.post(
            f"/v1/jobs/{job}/approval",
            json={"approval_id": pending["id"], "approve": False},
            headers=h,
        )
        assert wait_for(client, job, h, "done")["answer"] == "denied"

    slow, phone2 = client_for(world, "approve", approval_timeout=0.1)
    with slow:
        h2 = pair(slow, phone2, "two")
        job2 = slow.post("/v1/ask", json={"question": "b"}, headers=h2).json()["job_id"]
        assert wait_for(slow, job2, h2, "done")["answer"] == "denied"


def test_approval_needs_proper_json(world) -> None:
    client, phone = client_for(world, "approve")
    with client:
        h = pair(client, phone)
        job = client.post("/v1/ask", json={"question": "a"}, headers=h).json()["job_id"]
        wait_for(client, job, h, "waiting_approval")
        assert (
            client.post(
                f"/v1/jobs/{job}/approval",
                json={"approval_id": "x", "approve": "yes"},
                headers=h,
            ).status_code
            == 400
        )


def test_failures_are_reported_cleanly(world) -> None:
    client, phone = client_for(world, "fail")
    with client:
        h = pair(client, phone)
        job = client.post("/v1/ask", json={"question": "a"}, headers=h).json()["job_id"]
        assert wait_for(client, job, h, "error")["error"] == "model unreachable"
    crashing, phone2 = client_for(world, "crash")
    with crashing:
        h2 = pair(crashing, phone2, "two")
        job2 = crashing.post("/v1/ask", json={"question": "a"}, headers=h2).json()[
            "job_id"
        ]
        err = wait_for(crashing, job2, h2, "error")["error"]
        assert "RuntimeError" in err and "\x1b" not in err


def test_only_a_couple_of_jobs_run_at_once_and_jobs_can_be_cancelled(world) -> None:
    gate = asyncio.Event()
    client, phone = client_for(world, "block", gate=gate)
    with client:
        h = pair(client, phone)
        ids = [
            client.post("/v1/ask", json={"question": str(i)}, headers=h)
            for i in range(3)
        ]
        assert [r.status_code for r in ids] == [202, 202, 429]
        first = ids[0].json()["job_id"]
        assert client.post(f"/v1/jobs/{first}/cancel", headers=h).status_code == 200
        assert (
            client.get(f"/v1/jobs/{first}", headers=h).json()["status"] == "cancelled"
        )
        assert (
            client.post("/v1/ask", json={"question": "again"}, headers=h).status_code
            == 202
        )


def test_requests_are_rate_limited_per_device(world, monkeypatch) -> None:
    monkeypatch.setattr(api_module, "REQUESTS_PER_MINUTE", 5)
    client, phone = client_for(world)
    with client:
        h = pair(client, phone)
        codes = [client.get("/v1/status", headers=h).status_code for _ in range(8)]
    assert codes[:5] == [200] * 5 and 429 in codes[5:]


def test_reminders(world) -> None:
    client, phone = client_for(world)
    with client:
        h = pair(client, phone)
        added = client.post(
            "/v1/reminders", json={"text": "call mom", "when": "in 2 hours"}, headers=h
        )
        assert added.status_code == 201
        assert client.post(
            "/v1/reminders", json={"text": "call mom", "when": "in 2 hours"}, headers=h
        ).status_code in (200, 201)
        undated = client.post(
            "/v1/reminders", json={"text": "someday"}, headers=h
        ).json()["id"]
        listing = client.get("/v1/reminders", headers=h).json()["reminders"]
        assert {r["text"] for r in listing} >= {"call mom", "someday"}
        assert (
            client.post(
                "/v1/reminders", json={"text": "x", "when": "whenever"}, headers=h
            ).status_code
            == 400
        )
        assert (
            client.post("/v1/reminders", json={"text": ""}, headers=h).status_code
            == 400
        )
        assert (
            client.post(f"/v1/reminders/{undated}/done", headers=h).status_code == 200
        )
        assert (
            client.post(f"/v1/reminders/{undated}/done", headers=h).status_code == 404
        )
        assert client.post("/v1/reminders/abc/done", headers=h).status_code == 400
        assert client.post("/v1/reminders/1/explode", headers=h).status_code == 404


def test_snooze_and_due(world) -> None:
    client, phone = client_for(world)
    _, data = world
    with client:
        h = pair(client, phone)
        CommitmentStore(data).add("overdue", time.time() - 60)
        due = client.get("/v1/reminders/due", headers=h).json()["due"]
        assert [d["text"] for d in due] == ["overdue"]
        item = due[0]["id"]
        assert (
            client.post(
                f"/v1/reminders/{item}/snooze", json={"until": "in 3 hours"}, headers=h
            ).status_code
            == 200
        )
        assert client.get("/v1/reminders/due", headers=h).json()["due"] == []
        assert (
            client.post(
                f"/v1/reminders/{item}/snooze", json={"until": "soon"}, headers=h
            ).status_code
            == 400
        )


def test_responses_are_not_cacheable(world) -> None:
    client, phone = client_for(world)
    with client:
        h = pair(client, phone)
        res = client.get("/v1/status", headers=h)
        assert res.headers["cache-control"] == "no-store"
        assert res.headers["x-content-type-options"] == "nosniff"
