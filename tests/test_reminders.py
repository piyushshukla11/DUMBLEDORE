from __future__ import annotations

import asyncio
import stat
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from dumbledore.cli import app
from dumbledore.reminders import notify as notify_mod
from dumbledore.reminders.notify import send_notification
from dumbledore.reminders.parse import extract_commitment, parse_when
from dumbledore.reminders.scheduler import check_due, watch
from dumbledore.store.commitments import CommitmentStore
from dumbledore.tools.reminders import (
    AddReminderArgs,
    AddReminderTool,
    ListRemindersArgs,
    ListRemindersTool,
)

NOW = datetime(2026, 12, 1, 10, 0).astimezone()  # a Tuesday
runner = CliRunner()


def hm(dt: datetime | None) -> str | None:
    return dt.strftime("%a %H:%M") if dt else None


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("tomorrow at 5pm", "Wed 17:00"),
        ("in 2 hours", "Tue 12:00"),
        ("friday", "Fri 09:00"),
        ("by friday", "Fri 09:00"),
        ("next week", "Tue 10:00"),
        ("tonight", "Tue 20:00"),
        ("9am", "Wed 09:00"),
    ],
)
def test_parse_when(phrase: str, expected: str) -> None:
    assert hm(parse_when(phrase, NOW)) == expected


@pytest.mark.parametrize("phrase", ["", "   ", "5", "soon", "yesterday", "whenever"])
def test_parse_when_rejects(phrase: str) -> None:
    assert parse_when(phrase, NOW) is None


@pytest.mark.parametrize(
    ("sentence", "task", "when"),
    [
        ("remind me to call mom tomorrow at 5pm", "call mom", "Wed 17:00"),
        ("remind me tomorrow at 5pm to call mom", "call mom", "Wed 17:00"),
        ("I'll send the report by friday", "send the report", "Fri 09:00"),
        ("I need to fix the login bug", "fix the login bug", None),
        ("don't forget to buy milk in 2 hours", "buy milk", "Tue 12:00"),
        ("todo: review PR next week", "review PR", "Tue 10:00"),
        ("I'll check it at 9am", "check it", "Wed 09:00"),
        ("Sure, I'll look at it on monday", "look at it", "Mon 09:00"),
    ],
)
def test_extract_commitment(sentence: str, task: str, when: str | None) -> None:
    found = extract_commitment(sentence, NOW)
    assert found is not None
    assert found.task == task and hm(found.due) == when


@pytest.mark.parametrize(
    "sentence",
    [
        "hello there",
        "I will not do that",
        "the report is due friday",
        "remind me",
        "i'll x",
    ],
)
def test_extract_ignores_non_commitments(sentence: str) -> None:
    assert extract_commitment(sentence, NOW) is None


@pytest.fixture
def store(tmp_path: Path) -> CommitmentStore:
    return CommitmentStore(tmp_path / "data")


def test_store_is_private(store: CommitmentStore) -> None:
    assert stat.S_IMODE(store.db_path.stat().st_mode) == 0o600


def test_add_list_dedupe(store: CommitmentStore) -> None:
    first, created = store.add("Call mom", 100.0)
    again, created_again = store.add("call mom", 100.0)
    assert created and not created_again and first == again
    store.add("no date")
    items = store.list()
    assert [i.text for i in items] == ["Call mom", "no date"]  # undated last


def test_add_redacts_and_validates(store: CommitmentStore) -> None:
    secret = "ghp_" + "a" * 30
    item_id, _ = store.add(f"use token {secret} for deploy")
    item = store.get(item_id)
    assert item is not None and secret not in item.text
    with pytest.raises(ValueError):
        store.add("   ")


def test_status_changes(store: CommitmentStore) -> None:
    a, _ = store.add("a", 1.0)
    b, _ = store.add("b", 2.0)
    assert store.complete(a) and not store.complete(a)
    assert store.dismiss(b)
    assert store.list() == []
    assert len(store.list(include_closed=True)) == 2
    assert not store.snooze(a, 5.0)


def test_due_and_notified_once(store: CommitmentStore) -> None:
    store.add("late", 100.0)
    store.add("later", 10_000.0)
    sent: list[tuple[str, str]] = []
    fired = check_due(store, now=500.0, notify=lambda t, b: sent.append((t, b)) or True)
    assert [f.text for f in fired] == ["late"]
    assert sent == [("Reminder", "late")]
    assert check_due(store, now=600.0, notify=lambda t, b: True) == []


def test_snooze_rearms(store: CommitmentStore) -> None:
    item_id, _ = store.add("x", 100.0)
    check_due(store, now=200.0, notify=lambda t, b: True)
    assert store.snooze(item_id, 300.0)
    assert check_due(store, now=250.0, notify=lambda t, b: True) == []
    assert len(check_due(store, now=350.0, notify=lambda t, b: True)) == 1


def test_done_items_are_not_announced(store: CommitmentStore) -> None:
    item_id, _ = store.add("x", 100.0)
    store.complete(item_id)
    assert check_due(store, now=200.0, notify=lambda t, b: True) == []


def test_watch_loop_runs_until_stopped(store: CommitmentStore) -> None:
    store.add("x", time.time() - 5)
    ticks: list[float] = []
    seen: list[str] = []
    watch(
        store,
        interval=7,
        notify=lambda t, b: True,
        on_due=lambda i: seen.append(i.text),
        sleep=ticks.append,
        should_stop=lambda: len(ticks) >= 2,
    )
    assert ticks == [7, 7] and seen == ["x"]


def test_notify_uses_arg_list_and_strips_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    class Done:
        returncode = 0

    monkeypatch.setattr(notify_mod.shutil, "which", lambda n: "/usr/bin/notify-send")
    monkeypatch.setattr(
        notify_mod.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or Done()
    )
    assert send_notification("--urgency=critical", "hi\x1b[31m; rm -rf /\x00")
    cmd = calls[0]
    assert cmd[cmd.index("--") + 1] == "--urgency=critical"  # after "--", so inert
    assert "\x1b" not in cmd[-1] and "\x00" not in cmd[-1]


def test_notify_without_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(notify_mod.shutil, "which", lambda n: None)
    assert send_notification("a", "b") is False


def test_agent_tools(tmp_path: Path) -> None:
    add = AddReminderTool(tmp_path)
    res = asyncio.run(add.run(AddReminderArgs(text="ship it", when="tomorrow at 5pm")))
    assert res.ok and "Saved" in res.output
    bad = asyncio.run(add.run(AddReminderArgs(text="x", when="whenever")))
    assert not bad.ok
    listing = asyncio.run(ListRemindersTool(tmp_path).run(ListRemindersArgs()))
    assert "ship it" in listing.output
    assert add.risk.value == "write"  # always asks first


@pytest.fixture
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("DUMBLEDORE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DUMBLEDORE_CONFIG_FILE", str(tmp_path / "none.toml"))
    monkeypatch.setattr(notify_mod.shutil, "which", lambda n: None)
    return tmp_path


def test_cli_add_list_done(cli_env: Path) -> None:
    assert (
        runner.invoke(
            app, ["remind", "add", "call mom", "--when", "in 1 hour"]
        ).exit_code
        == 0
    )
    listing = runner.invoke(app, ["remind", "list"])
    assert "call mom" in listing.stdout
    assert runner.invoke(app, ["remind", "done", "1"]).exit_code == 0
    assert "No reminders" in runner.invoke(app, ["remind", "list"]).stdout
    assert runner.invoke(app, ["remind", "done", "1"]).exit_code == 1


def test_cli_rejects_bad_time(cli_env: Path) -> None:
    res = runner.invoke(app, ["remind", "add", "x", "--when", "whenever"])
    assert res.exit_code == 1


def test_cli_capture(cli_env: Path) -> None:
    res = runner.invoke(
        app, ["remind", "capture", "I'll send the report by friday", "--yes"]
    )
    assert res.exit_code == 0 and "Saved" in res.stdout
    assert "send the report" in runner.invoke(app, ["remind", "list"]).stdout
    none = runner.invoke(app, ["remind", "capture", "nice weather"])
    assert none.exit_code == 1


def test_cli_capture_decline(cli_env: Path) -> None:
    runner.invoke(app, ["remind", "capture", "I need to fix the bug"], input="n\n")
    assert "No reminders" in runner.invoke(app, ["remind", "list"]).stdout


def test_cli_snooze_and_check(cli_env: Path) -> None:
    store = CommitmentStore(cli_env / "data")
    store.add("overdue thing", (datetime.now() - timedelta(minutes=5)).timestamp())
    assert "Due: overdue thing" in runner.invoke(app, ["remind", "check"]).stdout
    assert "Nothing due" in runner.invoke(app, ["remind", "check"]).stdout
    assert runner.invoke(app, ["remind", "snooze", "1", "in 2 hours"]).exit_code == 0
    assert runner.invoke(app, ["remind", "snooze", "99", "tomorrow"]).exit_code == 1


def test_cli_service_unit(cli_env: Path) -> None:
    res = runner.invoke(app, ["remind", "service"])
    assert "ExecStart=" in res.stdout and "remind watch" in res.stdout
