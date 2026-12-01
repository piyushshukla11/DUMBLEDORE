from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from dumbledore.agent.loop import run_agent
from dumbledore.agent.policy import Decision, decide
from dumbledore.cli import app
from dumbledore.desktop import control as ctl
from dumbledore.desktop.control import (
    Blocked,
    ControlError,
    ControlSession,
    check_text,
    click_commands,
    detect_input_backend,
    key_commands,
    key_warning,
    parse_key,
    resolve_app,
    type_commands,
)
from dumbledore.tools import desktop as dtools
from dumbledore.tools.base import ToolRegistry
from dumbledore.tools.builtin import register_builtin_tools
from dumbledore.tools.desktop import (
    ClickArgs,
    ClickTool,
    KeyArgs,
    KeyTool,
    OpenAppArgs,
    OpenAppTool,
    TypeArgs,
    TypeTool,
)

runner = CliRunner()


class Recorder:
    def __init__(self) -> None:
        self.commands: list[list[str]] = []

    def __call__(self, cmd: list[str]) -> None:
        self.commands.append(cmd)


def make_session(tmp_path: Path, **kw) -> tuple[ControlSession, Recorder, list]:
    rec = Recorder()
    notes: list[tuple[str, str]] = []
    sleeps: list[float] = []
    kw.setdefault("countdown", 0)
    kw.setdefault("min_interval", 0)
    session = ControlSession(
        tmp_path,
        notify=lambda t, b: notes.append((t, b)) or True,
        sleep=sleeps.append,
        runner=rec,
        **kw,
    )
    session.notes = notes  # type: ignore[attr-defined]
    session.sleeps = sleeps  # type: ignore[attr-defined]
    return session, rec, notes


def test_parse_key() -> None:
    assert parse_key("ctrl+shift+t") == (["ctrl", "shift"], "t")
    assert parse_key("Enter") == ([], "Return")
    assert parse_key("alt+F4") == (["alt"], "F4")
    assert parse_key("pagedown") == ([], "Next")


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "+",
        "ctrl+",
        "ctrl+ctrl+a",
        "hyper+a",
        "ctrl+;",
        "a b",
        "f13",
        "ctrl+alt+$(id)",
    ],
)
def test_parse_key_rejects(bad: str) -> None:
    with pytest.raises(ControlError):
        parse_key(bad)


def test_key_warning_levels() -> None:
    assert key_warning("ctrl+l")[0] == "ok"
    assert key_warning("enter")[0] == "high"
    assert key_warning("delete")[0] == "high"
    assert key_warning("super+q")[0] == "high"
    assert key_warning("ctrl+alt+delete")[0] == "block"
    assert key_warning("ctrl+alt+f2")[0] == "block"
    assert key_warning("ctrl+alt+backspace")[0] == "block"


def test_check_text() -> None:
    check_text("hello world")
    with pytest.raises(ControlError):
        check_text("")
    with pytest.raises(ControlError, match="control"):
        check_text("line1\nline2")
    with pytest.raises(ControlError, match="control"):
        check_text("a\x1b[31mb")
    with pytest.raises(ControlError, match="longer"):
        check_text("x" * 501)
    with pytest.raises(Blocked, match="secret"):
        check_text("ghp_" + "a" * 30)
    with pytest.raises(Blocked):
        check_text("password=hunter2")


def test_backend_detection() -> None:
    has = lambda n: f"/bin/{n}" if n in {"ydotool", "xdotool"} else None
    assert detect_input_backend({"WAYLAND_DISPLAY": "w"}, has) == "ydotool"
    assert detect_input_backend({"DISPLAY": ":0"}, has) == "xdotool"
    with pytest.raises(ControlError, match="ydotool"):
        detect_input_backend({"WAYLAND_DISPLAY": "w"}, lambda n: None)
    with pytest.raises(ControlError, match="xdotool"):
        detect_input_backend({"DISPLAY": ":0"}, lambda n: None)
    with pytest.raises(ControlError):
        detect_input_backend({}, has)


def test_click_commands() -> None:
    assert click_commands("xdotool", 10, 20, "left") == [
        ["xdotool", "mousemove", "10", "20", "click", "1"]
    ]
    y = click_commands("ydotool", 10, 20, "right")
    assert y[0][:3] == ["ydotool", "mousemove", "--absolute"] and y[1] == [
        "ydotool",
        "click",
        "0xC1",
    ]
    for bad in [
        (-1, 0, "left"),
        (0, 99999, "left"),
        (1, 1, "double"),
        (1, 1, "left; ls"),
    ]:
        with pytest.raises(ControlError):
            click_commands("xdotool", *bad)


def test_type_and_key_commands_are_arg_lists() -> None:
    wt = lambda n: "/bin/wtype" if n == "wtype" else None
    none = lambda n: None
    text = "--help; rm -rf /"
    assert type_commands("xdotool", text) == [
        ["xdotool", "type", "--delay", "20", "--", text]
    ]
    assert type_commands("ydotool", text, wt) == [["wtype", "--", text]]
    assert type_commands("ydotool", text, none) == [["ydotool", "type", "--", text]]
    assert key_commands("xdotool", "ctrl+shift+t") == [
        ["xdotool", "key", "ctrl+shift+t"]
    ]
    assert key_commands("ydotool", "ctrl+l", wt) == [
        ["wtype", "-M", "ctrl", "-k", "l", "-m", "ctrl"]
    ]
    with pytest.raises(ControlError, match="wtype"):
        key_commands("ydotool", "ctrl+l", none)


def test_resolve_app() -> None:
    found = lambda n: f"/usr/bin/{n}"
    assert resolve_app("firefox", found) == "/usr/bin/firefox"
    for bad in ["", "../evil", "a b", "x;ls", "$(id)", "-rf", "/bin/sh", "a" * 80]:
        with pytest.raises(ControlError):
            resolve_app(bad, found)
    with pytest.raises(ControlError, match="No program"):
        resolve_app("nothere", lambda n: None)


def test_session_runs_commands_and_counts(tmp_path: Path) -> None:
    session, rec, _ = make_session(tmp_path)
    asyncio.run(session.perform([["a"], ["b"]]))
    assert rec.commands == [["a"], ["b"]] and session.count == 1


def test_session_action_cap(tmp_path: Path) -> None:
    session, rec, _ = make_session(tmp_path, max_actions=2)
    for _ in range(2):
        asyncio.run(session.perform([["x"]]))
    with pytest.raises(Blocked, match="limit"):
        asyncio.run(session.perform([["x"]]))
    assert len(rec.commands) == 2


def test_kill_switch_blocks_everything(tmp_path: Path) -> None:
    session, rec, _ = make_session(tmp_path)
    session.stop_file.write_text("stopped")
    with pytest.raises(Blocked, match="stopped"):
        asyncio.run(session.perform([["x"]]))
    assert rec.commands == []
    session.stop_file.unlink()
    asyncio.run(session.perform([["x"]]))
    assert rec.commands == [["x"]]


def test_countdown_notifies_once_and_can_be_cancelled(tmp_path: Path) -> None:
    session, _, notes = make_session(tmp_path, countdown=3)
    asyncio.run(session.perform([["x"]]))
    asyncio.run(session.perform([["y"]]))
    assert len(notes) == 1 and "desktop stop" in notes[0][1]
    assert 3 in session.sleeps  # type: ignore[attr-defined]

    cancelled, rec2, _ = make_session(tmp_path, countdown=3)
    cancelled._sleep = lambda s: cancelled.stop_file.write_text("x")  # type: ignore[assignment]
    with pytest.raises(Blocked, match="countdown"):
        asyncio.run(cancelled.perform([["x"]]))
    assert rec2.commands == []


def test_click_tool_never_touches_real_desktop(tmp_path: Path) -> None:
    session, rec, _ = make_session(tmp_path)
    tool = ClickTool(session, backend="xdotool")
    res = asyncio.run(tool.run(ClickArgs(x=5, y=6)))
    assert res.ok and "cannot be undone" in res.output
    assert rec.commands == [["xdotool", "mousemove", "5", "6", "click", "1"]]
    assert "5, 6" in (tool.warning(ClickArgs(x=5, y=6)) or "")


def test_type_tool_blocks_secrets_and_shows_text(tmp_path: Path) -> None:
    session, rec, _ = make_session(tmp_path)
    tool = TypeTool(session, backend="xdotool")
    secret = TypeArgs(text="token ghp_" + "q" * 30)
    assert decide(tool, secret) == Decision.DENY
    assert decide(tool, TypeArgs(text="hello"), auto_run_safe=True) == Decision.ASK
    assert "hello" in (tool.warning(TypeArgs(text="hello")) or "")
    assert not asyncio.run(tool.run(secret)).ok
    assert rec.commands == []


def test_key_tool_blocks_logout_combo(tmp_path: Path) -> None:
    session, rec, _ = make_session(tmp_path)
    tool = KeyTool(session, backend="xdotool")
    assert decide(tool, KeyArgs(combo="ctrl+alt+delete")) == Decision.DENY
    assert not asyncio.run(tool.run(KeyArgs(combo="ctrl+alt+delete"))).ok
    assert "HIGH RISK" in (tool.warning(KeyArgs(combo="enter")) or "")
    assert asyncio.run(tool.run(KeyArgs(combo="ctrl+l"))).ok
    assert rec.commands == [["xdotool", "key", "ctrl+l"]]


def test_open_app_tool(tmp_path: Path, monkeypatch) -> None:
    started: list[str] = []
    monkeypatch.setattr(dtools, "launch_app", started.append)
    monkeypatch.setattr(dtools, "resolve_app", lambda n: f"/usr/bin/{n}")
    session, _, _ = make_session(tmp_path)
    tool = OpenAppTool(session, backend="xdotool")
    assert asyncio.run(tool.run(OpenAppArgs(name="firefox"))).ok
    assert started == ["/usr/bin/firefox"]
    monkeypatch.undo()
    assert not asyncio.run(tool.run(OpenAppArgs(name="x; rm -rf /"))).ok


def test_desktop_tools_never_auto_run(tmp_path: Path) -> None:
    session, _, _ = make_session(tmp_path)
    for tool, args in [
        (ClickTool(session, "xdotool"), ClickArgs(x=1, y=1)),
        (OpenAppTool(session, "xdotool"), OpenAppArgs(name="firefox")),
    ]:
        assert decide(tool, args, auto_run_safe=True) == Decision.ASK


def test_tools_are_opt_in(tmp_path: Path) -> None:
    off = register_builtin_tools(
        ToolRegistry(), allowed_roots=[tmp_path], data_dir=tmp_path
    )
    assert off.get("desktop_click") is None
    session, _, _ = make_session(tmp_path)
    on = register_builtin_tools(
        ToolRegistry(),
        allowed_roots=[tmp_path],
        data_dir=tmp_path,
        desktop_session=session,
    )
    names = {t.name for t in on.list_tools()}
    assert {"desktop_click", "desktop_type", "desktop_key", "desktop_open_app"} <= names


class Scripted:
    def __init__(self, replies: list[dict]) -> None:
        self.replies = [json.dumps(r) for r in replies]

    async def chat(self, messages, **kw) -> str:
        return self.replies.pop(0)


def test_agent_cannot_click_without_approval(tmp_path: Path) -> None:
    session, rec, _ = make_session(tmp_path)
    registry = register_builtin_tools(
        ToolRegistry(),
        allowed_roots=[tmp_path],
        data_dir=tmp_path,
        desktop_session=session,
    )
    llm = Scripted(
        [{"tool": "desktop_click", "args": {"x": 1, "y": 1}}, {"answer": "ok"}]
    )
    asyncio.run(run_agent("click", llm=llm, registry=registry, auto_run_safe=True))
    assert rec.commands == []

    async def yes(tool, args) -> bool:
        return True

    llm = Scripted(
        [{"tool": "desktop_click", "args": {"x": 1, "y": 1}}, {"answer": "ok"}]
    )
    session2, rec2, _ = make_session(tmp_path)
    reg2 = register_builtin_tools(
        ToolRegistry(),
        allowed_roots=[tmp_path],
        data_dir=tmp_path,
        desktop_session=session2,
    )
    for t in reg2.list_tools():
        if t.name == "desktop_click":
            t._backend = "xdotool"  # type: ignore[attr-defined]
    asyncio.run(run_agent("click", llm=llm, registry=reg2, approve=yes))
    assert len(rec2.commands) == 1


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("DUMBLEDORE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DUMBLEDORE_CONFIG_FILE", str(tmp_path / "none.toml"))
    monkeypatch.delenv("DUMBLEDORE_DESKTOP_CONTROL", raising=False)
    return tmp_path


def test_cli_stop_resume_status(env: Path) -> None:
    status = runner.invoke(app, ["desktop", "status"])
    assert "Desktop control: off" in status.stdout and "not tripped" in status.stdout
    assert runner.invoke(app, ["desktop", "stop"]).exit_code == 0
    assert (env / "data" / ctl.STOP_FILE).exists()
    assert "STOPPED" in runner.invoke(app, ["desktop", "status"]).stdout
    assert runner.invoke(app, ["desktop", "resume"]).exit_code == 0
    assert not (env / "data" / ctl.STOP_FILE).exists()


def test_cli_stop_stops_a_live_session(env: Path) -> None:
    session, rec, _ = make_session(env / "data")
    (env / "data").mkdir(exist_ok=True)
    runner.invoke(app, ["desktop", "stop"])
    with pytest.raises(Blocked):
        asyncio.run(session.perform([["x"]]))
    assert rec.commands == []
