from __future__ import annotations

import asyncio
import json
import stat
import subprocess
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from dumbledore import cli
from dumbledore.automation.brief import build_brief, headline
from dumbledore.automation.runner import Automator, check_paths
from dumbledore.automation.schedule import Schedule, ScheduleError
from dumbledore.automation.store import AutomationError, AutomationStore
from dumbledore.cli import app
from dumbledore.config import Settings
from dumbledore.store.action_log import ActionLog
from dumbledore.store.commitments import CommitmentStore

runner = CliRunner()
NOW = datetime(2026, 12, 2, 10, 0).astimezone()  # a Wednesday


# ---- schedules ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "normal"),
    [
        ("every 30m", "every 30m"),
        ("Every 2 hours", "every 2h"),
        ("hourly", "every 1h"),
        ("daily@8:30", "daily@08:30"),
        ("daily", "daily@09:00"),
        ("weekly@FRI 17:00", "weekly@fri 17:00"),
    ],
)
def test_schedules_parse(text: str, normal: str) -> None:
    assert Schedule.parse(text).text == normal


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "sometimes",
        "every 0m",
        "every 99999h",
        "daily@25:00",
        "daily@10:99",
        "weekly@funday 10:00",
        "every -5m",
        "0 * * * *",
    ],
)
def test_bad_schedules(bad: str) -> None:
    with pytest.raises(ScheduleError):
        Schedule.parse(bad)


def test_next_run_times() -> None:
    assert Schedule.parse("every 30m").next_after(NOW) == NOW + timedelta(minutes=30)
    morning = Schedule.parse("daily@08:30").next_after(
        NOW
    )  # 10:00 is past 08:30, so tomorrow
    assert (morning.day, morning.hour, morning.minute) == (3, 8, 30)
    later = Schedule.parse("daily@17:00").next_after(NOW)
    assert (later.day, later.hour) == (2, 17)
    friday = Schedule.parse("weekly@fri 17:00").next_after(NOW)
    assert friday.weekday() == 4 and friday.day == 4 and friday.hour == 17
    same_day = Schedule.parse("weekly@wed 09:00").next_after(NOW)  # already past today
    assert same_day.day == 9


def test_is_due() -> None:
    created = NOW - timedelta(hours=2)
    every = Schedule.parse("every 30m")
    assert every.is_due(None, NOW, created)
    assert not every.is_due(NOW - timedelta(minutes=10), NOW, created)
    assert every.is_due(NOW - timedelta(minutes=31), NOW, created)
    daily = Schedule.parse("daily@08:30")
    assert not daily.is_due(
        NOW.replace(hour=8, minute=31), NOW, created
    )  # already ran today
    assert daily.is_due(NOW - timedelta(days=1), NOW, created)


# ---- store -------------------------------------------------------------------------


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    root = tmp_path / "proj"
    root.mkdir()
    return Settings(data_dir=tmp_path / "data", allowed_roots=[root])


@pytest.fixture
def store(settings: Settings) -> AutomationStore:
    return AutomationStore(settings.data_dir)


def test_store_is_private_and_validates(store: AutomationStore) -> None:
    assert stat.S_IMODE(store.db_path.stat().st_mode) == 0o600
    rule = store.add_rule("morning", "brief", "daily@8:30", {})
    assert rule.schedule == "daily@08:30" and rule.enabled
    with pytest.raises(AutomationError, match="already"):
        store.add_rule("morning", "brief", "daily", {})
    for bad_name in ("", "Bad Name", "1abc", "x" * 40, "../etc"):
        with pytest.raises(AutomationError):
            store.add_rule(bad_name, "brief", "daily", {})
    with pytest.raises(AutomationError, match="kind"):
        store.add_rule("x", "run_shell", "daily", {})
    with pytest.raises(ScheduleError):
        store.add_rule("y", "brief", "whenever", {})


def test_enable_disable_remove(store: AutomationStore) -> None:
    store.add_rule("a", "brief", "daily", {})
    assert store.set_enabled("a", False) and store.get_rule("a").enabled is False  # type: ignore[union-attr]
    assert not store.set_enabled("zzz", True)
    assert store.remove_rule("a") and not store.remove_rule("a")


def test_inbox_cleans_caps_and_marks_read(store: AutomationStore) -> None:
    secret = "ghp_" + "a" * 30
    item = store.post(
        "r", "title \x1b[31m" + secret, "body " + secret + "\x1b[2J" + "x" * 9000
    )
    shown = store.read(item)
    assert shown is not None and shown.is_read
    assert (
        secret not in shown.title + shown.body
        and "\x1b" not in shown.title + shown.body
    )
    assert len(shown.body) <= 4000
    assert store.inbox(unread_only=True) == [] and len(store.inbox()) == 1
    assert store.read(999) is None and store.clear_inbox() == 1


def test_inbox_keeps_only_the_latest(store: AutomationStore, monkeypatch) -> None:
    import dumbledore.automation.store as module

    monkeypatch.setattr(module, "MAX_INBOX", 3)
    for i in range(6):
        store.post("r", f"item {i}", "b")
    assert [i.title for i in store.inbox()] == ["item 5", "item 4", "item 3"]


# ---- brief ---------------------------------------------------------------------------


def test_brief_lists_what_matters(settings: Settings) -> None:
    items = CommitmentStore(settings.data_dir)
    items.add("pay rent", (NOW - timedelta(days=1)).timestamp())
    items.add("send report", (NOW + timedelta(hours=3)).timestamp())
    items.add("someday thing")
    log = ActionLog(settings.data_dir)
    log.record(
        tool="write_file",
        args={},
        risk="write",
        decision="ask",
        approved=True,
        ok=True,
        undo={"kind": "write"},
    )
    log.record(
        tool="read_file", args={}, risk="read", decision="allow", approved=True, ok=True
    )
    text = asyncio.run(build_brief(settings, now=NOW))
    assert "Wednesday 02 December" in text
    assert "OVERDUE" in text and "pay rent" in text and "send report" in text
    assert "1 without a date" in text
    assert "write_file x1" in text and "1 change(s) can still be undone" in text
    assert headline(text) == "Your day: 1 overdue, 1 due soon"


def test_brief_when_there_is_nothing(settings: Settings) -> None:
    text = asyncio.run(build_brief(settings, now=NOW))
    assert "Nothing open." in text and "Nothing." in text
    assert headline(text) == "Your day: nothing urgent"


def test_brief_includes_the_project_state(settings: Settings) -> None:
    root = settings.allowed_roots[0]
    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@e.c",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@e.c",
    }
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=root, check=True)
    (root / "a.txt").write_text("x")
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(
        ["git", "commit", "-qm", "init"],
        cwd=root,
        check=True,
        env={**__import__("os").environ, **env},
    )
    (root / "b.txt").write_text("y")
    assert "on main, 1 uncommitted file(s)" in asyncio.run(
        build_brief(settings, now=NOW)
    )


# ---- the automator ---------------------------------------------------------------------


def make(
    settings: Settings, store: AutomationStore, clock: datetime = NOW, **kw
) -> tuple[Automator, list[tuple[str, str]]]:
    # Rules are created with the real clock; the tests run on a fixed one, so backdate them.
    import sqlite3

    conn = sqlite3.connect(store.db_path)
    conn.execute(
        "UPDATE rules SET created_at = ?", ((NOW - timedelta(days=2)).timestamp(),)
    )
    conn.commit()
    conn.close()
    told: list[tuple[str, str]] = []
    automator = Automator(
        settings,
        store,
        notify=lambda t, b: told.append((t, b)) or True,
        clock=lambda: clock,
        **kw,
    )
    return automator, told


def run(coro):
    return asyncio.run(coro)


def test_a_due_brief_posts_and_notifies_once(
    settings: Settings, store: AutomationStore
) -> None:
    store.add_rule("morning", "brief", "daily@08:30", {})
    later = NOW + timedelta(days=1)
    automator, told = make(settings, store, clock=later)
    first = run(automator.run_due())
    assert (
        [r.rule for r in first] == ["morning"] and told and told[0][0] == "Dumbledore"
    )
    assert store.inbox()[0].title == "Morning brief"
    assert run(automator.run_due()) == []  # not due again until tomorrow


def test_disabled_rules_do_not_run(settings: Settings, store: AutomationStore) -> None:
    store.add_rule("morning", "brief", "every 1m", {})
    store.set_enabled("morning", False)
    automator, _ = make(settings, store, clock=NOW + timedelta(hours=1))
    assert run(automator.run_due()) == []


def test_log_watcher_baselines_then_reports_only_new_errors(
    settings: Settings, store: AutomationStore
) -> None:
    log = settings.allowed_roots[0] / "app.log"
    log.write_text("ERROR old problem 1\nERROR old problem 2\n")
    store.add_rule("applog", "watch_log", "every 5m", {"path": str(log)})
    clock = NOW + timedelta(hours=1)
    automator, told = make(settings, store, clock=clock)
    assert run(automator.run_due())[0].status.startswith("baseline")
    assert told == []  # old lines are never reported

    with log.open("a") as handle:
        handle.write(
            "INFO fine\nERROR db refused connection 1\nERROR db refused connection 2\n"
        )
    automator._clock = lambda: clock + timedelta(minutes=10)
    result = run(automator.run_due())[0]
    assert result.posted and "2 new error line(s)" in result.status
    assert "2 new error line(s) in app.log" in told[0][0]
    assert "db refused connection" in store.inbox()[0].body

    automator._clock = lambda: clock + timedelta(minutes=20)
    assert run(automator.run_due())[0].status == "no new lines"
    with log.open("a") as handle:
        handle.write("INFO all good\n")
    automator._clock = lambda: clock + timedelta(minutes=30)
    assert "no errors" in run(automator.run_due())[0].status


def test_log_watcher_survives_rotation_and_missing_files(
    settings: Settings, store: AutomationStore
) -> None:
    log = settings.allowed_roots[0] / "app.log"
    store.add_rule("applog", "watch_log", "every 5m", {"path": str(log)})
    clock = NOW + timedelta(hours=1)
    automator, told = make(settings, store, clock=clock)
    assert "does not exist" in run(automator.run_due())[0].status
    log.write_text("INFO a long first line of text\n" * 5)
    automator._clock = lambda: clock + timedelta(minutes=10)
    run(automator.run_due())  # baseline
    log.write_text("ERROR fresh after rotation\n")  # smaller than before
    automator._clock = lambda: clock + timedelta(minutes=20)
    assert run(automator.run_due())[0].posted and told


def test_log_watcher_refuses_files_outside_the_allowed_folders(
    settings: Settings, store: AutomationStore, tmp_path: Path
) -> None:
    outside = tmp_path / "other.log"
    outside.write_text("ERROR x\n")
    with pytest.raises(ValueError, match="outside allowed"):
        run(check_paths(settings, "watch_log", {"path": str(outside)}))
    store.add_rule(
        "sneaky", "watch_log", "every 5m", {"path": str(outside)}
    )  # e.g. edited by hand
    automator, _ = make(settings, store, clock=NOW + timedelta(hours=1))
    result = run(automator.run_due())[0]
    assert result.status.startswith("error") and "outside allowed" in result.status
    assert [i.title for i in store.inbox()] == ["Automation sneaky failed"]
    run(automator.run_due())  # the same failure is not posted again and again
    assert len(store.inbox()) == 1


def git(root: Path, *args: str) -> None:
    env = {
        **__import__("os").environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@e.c",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@e.c",
    }
    subprocess.run(["git", *args], cwd=root, check=True, env=env, capture_output=True)


def test_git_watcher_reports_changes_once(
    settings: Settings, store: AutomationStore
) -> None:
    root = settings.allowed_roots[0]
    git(root, "init", "-q", "-b", "main")
    (root / "a.txt").write_text("x")
    git(root, "add", ".")
    git(root, "commit", "-qm", "init")
    store.add_rule("repo", "watch_git", "every 1h", {"repo": str(root)})
    clock = NOW + timedelta(hours=2)
    automator, told = make(settings, store, clock=clock)
    assert run(automator.run_due())[0].status == "clean" and told == []
    (root / "b.txt").write_text("y")
    automator._clock = lambda: clock + timedelta(hours=2)
    result = run(automator.run_due())[0]
    assert (
        result.posted
        and "1 uncommitted file(s)" in result.status
        and "1 uncommitted file(s)" in told[0][0]
    )
    automator._clock = lambda: clock + timedelta(hours=4)
    assert run(automator.run_due())[0].status == "unchanged since the last report"
    assert len(told) == 1  # no nagging


def test_ask_automation_is_read_only_and_cannot_approve_anything(
    settings: Settings, store: AutomationStore
) -> None:
    root = settings.allowed_roots[0]
    (root / "TODO.txt").write_text("write a file called made.txt\n")
    store.add_rule("weekly", "ask", "every 1h", {"prompt": "summarise TODO.txt"})
    seen_tools: list[str] = []

    class Model:
        def __init__(self) -> None:
            self.replies = [
                {"tool": "write_file", "args": {"path": "made.txt", "content": "x"}},
                {"tool": "read_file", "args": {"path": "TODO.txt"}},
                {"answer": "It asks you to write a file."},
            ]

        async def chat(self, messages, **kw) -> str:
            if not seen_tools:
                seen_tools.append(
                    messages[0].content
                    if hasattr(messages[0], "content")
                    else messages[0]["content"]
                )
            return json.dumps(self.replies.pop(0))

    @asynccontextmanager
    async def factory():
        yield Model()

    automator, _ = make(
        settings, store, clock=NOW + timedelta(hours=2), llm_factory=factory
    )
    result = run(automator.run_due())[0]
    assert result.status == "ok" and "write a file" in store.inbox()[0].body
    assert not (root / "made.txt").exists()
    tools_text = seen_tools[0].split("Available tools:\n", 1)[1]
    names = {t["name"] for t in json.loads(tools_text.split("\n\nSystem facts:", 1)[0])}
    assert "read_file" in names
    assert not names & {
        "write_file",
        "apply_patch",
        "run_command",
        "run_tests",
        "remember",
        "move_file",
        "add_reminder",
    }


def test_ask_without_a_model_reports_the_problem(
    settings: Settings, store: AutomationStore
) -> None:
    store.add_rule("weekly", "ask", "every 1h", {"prompt": "x"})
    automator, _ = make(settings, store, clock=NOW + timedelta(hours=2))
    assert "No model" in run(automator.run_due())[0].status


def test_one_failing_rule_does_not_stop_the_others(
    settings: Settings, store: AutomationStore
) -> None:
    store.add_rule("bad", "watch_log", "every 5m", {"path": "/nonexistent/x.log"})
    store.add_rule("good", "brief", "every 5m", {})
    automator, _ = make(settings, store, clock=NOW + timedelta(hours=1))
    statuses = {r.rule: r.status for r in run(automator.run_due())}
    assert statuses["good"] == "ok" and statuses["bad"].startswith("error")


# ---- command line --------------------------------------------------------------------------


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "proj"
    root.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setenv("DUMBLEDORE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DUMBLEDORE_ALLOWED_ROOTS", str(root))
    monkeypatch.setenv("DUMBLEDORE_CONFIG_FILE", str(tmp_path / "none.toml"))
    return root


def test_brief_command(env: Path) -> None:
    res = runner.invoke(app, ["brief"])
    assert (
        res.exit_code == 0 and "Reminders" in res.stdout and "What I did" in res.stdout
    )


def test_automate_commands(env: Path) -> None:
    assert "No automations" in runner.invoke(app, ["automate", "list"]).stdout
    assert runner.invoke(app, ["automate", "add", "morning", "brief"]).exit_code == 0
    (env / "app.log").write_text("INFO x\n")
    assert (
        runner.invoke(
            app,
            ["automate", "add", "applog", "log", "app.log", "--schedule", "every 10m"],
        ).exit_code
        == 0
    )
    listing = runner.invoke(app, ["automate", "list"]).stdout
    assert "daily@08:30" in listing and "every 10m" in listing and "never" in listing
    for bad in (
        ["automate", "add", "x", "log"],  # needs a target
        ["automate", "add", "x", "shell", "ls"],  # not a kind
        ["automate", "add", "y", "brief", "--schedule", "whenever"],
        ["automate", "add", "z", "log", "/etc/passwd"],  # outside the allowed folders
        ["automate", "add", "morning", "brief"],  # duplicate
    ):
        assert runner.invoke(app, bad).exit_code == 1, bad
    assert runner.invoke(app, ["automate", "disable", "morning"]).exit_code == 0
    assert "[off]" in runner.invoke(app, ["automate", "list"]).stdout
    assert runner.invoke(app, ["automate", "enable", "morning"]).exit_code == 0
    assert runner.invoke(app, ["automate", "remove", "morning"]).exit_code == 0
    assert runner.invoke(app, ["automate", "remove", "morning"]).exit_code == 1


def test_run_once_and_the_inbox(env: Path, monkeypatch) -> None:
    from dumbledore.reminders import notify

    monkeypatch.setattr(notify.shutil, "which", lambda n: None)
    runner.invoke(
        app, ["automate", "add", "frequent", "brief", "--schedule", "every 1m"]
    )
    store_file = env.parent / "data" / "automation.db"
    import sqlite3

    conn = sqlite3.connect(store_file)
    conn.execute("UPDATE rules SET created_at = created_at - 3600")
    conn.commit()
    conn.close()
    res = runner.invoke(app, ["automate", "run", "--once"])
    assert res.exit_code == 0 and "frequent: ok" in res.stdout
    assert "Morning brief" in runner.invoke(app, ["inbox", "list"]).stdout
    assert "Reminders" in runner.invoke(app, ["inbox", "read", "1"]).stdout
    assert "Inbox is empty" in runner.invoke(app, ["inbox", "list"]).stdout
    assert "Morning brief" in runner.invoke(app, ["inbox", "list", "--all"]).stdout
    assert runner.invoke(app, ["inbox", "read", "99"]).exit_code == 1
    assert "Deleted 1" in runner.invoke(app, ["inbox", "clear"]).stdout


def test_service_unit(env: Path) -> None:
    out = runner.invoke(app, ["automate", "service"]).stdout
    assert "ExecStart=" in out and "automate run" in out


def test_brief_ai_flag_uses_the_model_and_survives_without_one(
    env: Path, monkeypatch
) -> None:
    import httpx

    from dumbledore.llm import LLMClient

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "Good morning! Nothing is urgent."}}
                ]
            },
        )

    monkeypatch.setattr(
        cli,
        "_make_client",
        lambda s: LLMClient(
            s.base_url, s.model, transport=httpx.MockTransport(handler)
        ),
    )
    assert "Good morning" in runner.invoke(app, ["brief", "--ai"]).stdout

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    monkeypatch.setattr(
        cli,
        "_make_client",
        lambda s: LLMClient(s.base_url, s.model, transport=httpx.MockTransport(down)),
    )
    res = runner.invoke(app, ["brief", "--ai"])
    assert (
        res.exit_code == 0
        and "model unavailable" in res.stdout
        and "Reminders" in res.stdout
    )
