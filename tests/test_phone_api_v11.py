from __future__ import annotations

import time
from pathlib import Path

import pytest

pytest.importorskip("starlette")

from starlette.testclient import TestClient

from dumbledore.agent.loop import AgentResult
from dumbledore.automation.store import AutomationStore
from dumbledore.config import Settings
from dumbledore.phone.api import PROTOCOL, build_app
from dumbledore.phone.jobs import JobManager
from dumbledore.phone.pairing import PhoneState
from dumbledore.store.commitments import CommitmentStore
from dumbledore.store.memory import MemoryStore


async def planning_runner(question, approve, on_event, on_plan=None) -> AgentResult:
    if on_plan:
        on_plan(["read the log\x1b[2J", "report"])
    return AgentResult(
        ok=True,
        answer="partly done",
        steps=4,
        plan=["read the log", "report"],
        partial=True,
    )


@pytest.fixture
def world(tmp_path: Path):
    root = tmp_path / "proj"
    root.mkdir()
    settings = Settings(data_dir=tmp_path / "data", allowed_roots=[root])
    phone = PhoneState(settings.data_dir)
    app = build_app(
        phone,
        JobManager(planning_runner),
        settings.data_dir,
        model="qwen",
        settings=settings,
    )
    return settings, phone, app


def pair(client: TestClient, phone: PhoneState) -> dict[str, str]:
    res = client.post("/v1/pair", json={"code": phone.new_code(), "device_name": "p"})
    return {"Authorization": f"Bearer {res.json()['token']}"}


def test_status_announces_the_protocol_version(world) -> None:
    _, phone, app = world
    with TestClient(app) as client:
        assert (
            client.get("/v1/status", headers=pair(client, phone)).json()["protocol"]
            == PROTOCOL
            == "1.1"
        )


def test_a_job_reports_its_plan_and_whether_it_ran_out_of_steps(world) -> None:
    _, phone, app = world
    with TestClient(app) as client:
        h = pair(client, phone)
        job = client.post("/v1/ask", json={"question": "do it"}, headers=h).json()[
            "job_id"
        ]
        for _ in range(100):
            view = client.get(f"/v1/jobs/{job}", headers=h).json()
            if view["status"] == "done":
                break
            time.sleep(0.02)
    assert view["partial"] is True and view["plan"] == ["read the log", "report"]
    assert "\x1b" not in "".join(view["plan"])


def test_the_new_endpoints_need_a_token(world) -> None:
    _, _, app = world
    with TestClient(app) as client:
        for method, path in [
            ("get", "/v1/inbox"),
            ("post", "/v1/inbox/1/read"),
            ("get", "/v1/brief"),
            ("get", "/v1/memory"),
        ]:
            assert getattr(client, method)(path).status_code == 401, path


def test_inbox_lists_marks_read_and_cleans(world) -> None:
    settings, phone, app = world
    store = AutomationStore(settings.data_dir)
    first = store.post(
        "applog", "3 new errors \x1b[31m", "ERROR db refused ghp_" + "a" * 30
    )
    store.post("morning", "Morning brief", "all quiet")
    with TestClient(app) as client:
        h = pair(client, phone)
        items = client.get("/v1/inbox", headers=h).json()["items"]
        assert items[0]["title"] == "Morning brief" and len(items) == 2
        text = str(items)
        assert "ghp_" not in text and "\x1b" not in text
        read = client.post(f"/v1/inbox/{first}/read", headers=h)
        assert read.status_code == 200 and read.json()["read"] is True
        unread = client.get("/v1/inbox?unread=1", headers=h).json()["items"]
        assert [i["title"] for i in unread] == ["Morning brief"]
        assert client.post("/v1/inbox/999/read", headers=h).status_code == 404
        assert client.post("/v1/inbox/abc/read", headers=h).status_code == 400


def test_brief_comes_from_the_same_code_as_the_command(world) -> None:
    settings, phone, app = world
    CommitmentStore(settings.data_dir).add("pay rent", time.time() - 3600)
    with TestClient(app) as client:
        brief = client.get("/v1/brief", headers=pair(client, phone)).json()["brief"]
    assert "Reminders" in brief and "OVERDUE" in brief and "pay rent" in brief


def test_brief_is_unavailable_without_settings(tmp_path: Path) -> None:
    phone = PhoneState(tmp_path)
    app = build_app(phone, JobManager(planning_runner), tmp_path)
    with TestClient(app) as client:
        assert client.get("/v1/brief", headers=pair(client, phone)).status_code == 404


def test_memory_is_read_only_from_the_phone(world) -> None:
    settings, phone, app = world
    memory = MemoryStore(settings.data_dir)
    memory.add("I use pytest and ruff", kind="preference", pinned=True)
    memory.add("The API lives in src/server", kind="project")
    with TestClient(app) as client:
        h = pair(client, phone)
        notes = client.get("/v1/memory", headers=h).json()["notes"]
        assert [n["text"] for n in notes] == [
            "I use pytest and ruff",
            "The API lives in src/server",
        ]
        assert notes[0]["pinned"] is True and notes[0]["kind"] == "preference"
        assert (
            client.post("/v1/memory", json={"text": "x"}, headers=h).status_code == 405
        )
        assert client.delete("/v1/memory", headers=h).status_code == 405
    assert len(memory.list()) == 2
