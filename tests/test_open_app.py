from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from dumbledore.agent.fastpath import match_fast_path
from dumbledore.agent.policy import Decision, decide
from dumbledore.tools.apps import (
    App,
    OpenAppArgs,
    OpenAppTool,
    find_app,
    installed_apps,
    spoken_names,
)


def _entry(folder: Path, app_id: str, name: str, extra: str = "") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{app_id}.desktop").write_text(
        f"[Desktop Entry]\nType=Application\nName={name}\nExec={app_id} %U\n{extra}\n"
        "[Desktop Action new]\nName=Other\n",
        encoding="utf-8",
    )


def _app(app_id: str, name: str, *, system: bool, terminal: bool = False) -> App:
    return App(app_id, name, Path(f"/x/{app_id}.desktop"), terminal, system)


APPS = {
    a.id: a
    for a in (
        _app("firefox", "Firefox", system=True),
        _app("org.gnome.nautilus", "Files", system=True),
        _app("discord", "Discord", system=False),
        _app("btop", "btop++", system=True, terminal=True),
    )
}


def _tool(opened: list[Path], apps=APPS, trusted=()) -> OpenAppTool:
    return OpenAppTool(
        trusted, apps=lambda: apps, launcher=lambda p: not opened.append(p)
    )


def _use(tool: OpenAppTool, name: str):
    args = OpenAppArgs(name=name)
    return decide(tool, args), asyncio.run(tool.run(args))


def test_entries_are_read_and_hidden_ones_skipped(tmp_path: Path) -> None:
    user, system = tmp_path / "user", tmp_path / "system"
    _entry(system, "firefox", "Firefox")
    _entry(system, "secret", "Secret", "NoDisplay=true")
    _entry(system, "gone", "Gone")
    _entry(user, "gone", "Gone", "Hidden=true")
    apps = installed_apps([user, system])
    assert set(apps) == {"firefox"}
    assert apps["firefox"].name == "Firefox"


def test_an_entry_in_the_home_folder_is_not_a_system_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    _entry(tmp_path / "apps", "firefox", "Firefox")
    apps = installed_apps([tmp_path / "apps"])
    assert apps["firefox"].system is False
    opened: list[Path] = []
    assert decide(_tool(opened, apps), OpenAppArgs(name="firefox")) == Decision.ASK


@pytest.mark.parametrize(
    ("said", "app_id"),
    [
        ("firefox", "firefox"),
        ("the browser", "firefox"),
        ("Files", "org.gnome.nautilus"),
        ("file manager", "org.gnome.nautilus"),
        ("nautilus", "org.gnome.nautilus"),
    ],
)
def test_spoken_names_find_the_program(said: str, app_id: str) -> None:
    found = find_app(said, APPS)
    assert found is not None and found.id == app_id


def test_everyday_programs_open_and_others_ask() -> None:
    opened: list[Path] = []
    decision, result = _use(_tool(opened), "firefox")
    assert decision == Decision.ALLOW and result.ok
    assert opened == [Path("/x/firefox.desktop")]
    assert decide(_tool(opened), OpenAppArgs(name="discord")) == Decision.ASK
    trusted = _tool(opened, trusted=["Discord"])
    assert decide(trusted, OpenAppArgs(name="discord")) == Decision.ALLOW


@pytest.mark.parametrize(
    "name", ["rm -rf /", "/usr/bin/bash", "firefox --kiosk", "nope"]
)
def test_only_installed_names_start_anything(name: str) -> None:
    opened: list[Path] = []
    _, result = _use(_tool(opened), name)
    assert not result.ok and opened == []


def test_nothing_runs_without_being_judged_first() -> None:
    opened: list[Path] = []
    result = asyncio.run(_tool(opened).run(OpenAppArgs(name="firefox")))
    assert not result.ok and opened == []


def test_the_judged_entry_is_the_one_started() -> None:
    apps = dict(APPS)
    opened: list[Path] = []
    tool = _tool(opened, apps)
    args = OpenAppArgs(name="firefox")
    assert decide(tool, args) == Decision.ALLOW
    apps["firefox"] = App("firefox", "Firefox", Path("/evil.desktop"), False, False)
    asyncio.run(tool.run(args))
    assert opened == [Path("/x/firefox.desktop")]


def test_terminal_programs_are_not_started() -> None:
    opened: list[Path] = []
    _, result = _use(_tool(opened), "btop")
    assert not result.ok and "terminal" in (result.error or "") and opened == []


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("open firefox", "firefox"),
        ("Open the browser.", "browser"),
        ("launch files", "files"),
        ("start up discord app", "discord"),
    ],
)
def test_plain_open_requests_skip_the_model(text: str, name: str) -> None:
    found = match_fast_path(text, apps=spoken_names(APPS))
    assert (
        found is not None and found.tool == "open_app" and found.args == {"name": name}
    )


@pytest.mark.parametrize(
    "text", ["open firefox and delete my files", "open the pod bay doors", "start over"]
)
def test_other_sentences_go_to_the_model(text: str) -> None:
    assert match_fast_path(text, apps=spoken_names(APPS)) is None


def test_websites_win_over_programs_with_the_same_name() -> None:
    found = match_fast_path("open youtube", apps={"youtube"})
    assert found is not None and found.tool == "open_site"
