from __future__ import annotations

import asyncio
import io
import subprocess
import wave
from pathlib import Path

import pytest
from typer.testing import CliRunner

from dumbledore import cli
from dumbledore.agent.fastpath import match_fast_path
from dumbledore.agent.policy import Decision, decide
from dumbledore.config import Settings
from dumbledore.safety.classifier import SafetyLevel
from dumbledore.tools.web import OpenSiteArgs, OpenSiteTool
from dumbledore.voice import earcons


def _tool(opened: list[str] | None = None, **kw) -> OpenSiteTool:
    return OpenSiteTool(
        opener=(lambda url: opened.append(url) or True)
        if opened is not None
        else (lambda url: True),
        **kw,
    )


def _decision(tool: OpenSiteTool, site: str, search: str | None = None) -> Decision:
    return decide(tool, OpenSiteArgs(site=site, search=search))


@pytest.mark.parametrize(
    "site",
    [
        "youtube",
        "YouTube",
        "github",
        "https://music.youtube.com/watch?v=1",
        "https://www.youtube.com/",
    ],
)
def test_trusted_sites_open_without_a_question(site: str) -> None:
    assert _decision(_tool(), site) == Decision.ALLOW


@pytest.mark.parametrize(
    "site",
    [
        "https://evilyoutube.com",
        "https://youtube.com.evil.example",
        "https://example.org",
        "https://youtube.com:8443",
        "https://203.0.113.9/login",
        "evil.example",
    ],
)
def test_other_sites_and_lookalikes_ask_first(site: str) -> None:
    assert _decision(_tool(), site) == Decision.ASK


@pytest.mark.parametrize(
    "site",
    [
        "http://youtube.com",
        "javascript:alert(1)",
        "file:///etc/passwd",
        "data:text/html,hi",
        "https://youtube.com@evil.example",
        "https://user:pw@youtube.com",
        "https://yоutube.com",  # a Cyrillic letter
        "https://youtube.com/\x07",
        "ftp://youtube.com",
    ],
)
def test_unsafe_links_are_refused_whatever_the_user_answers(site: str) -> None:
    tool = _tool()
    verdict = tool.assess(OpenSiteArgs(site=site))
    assert verdict is not None and verdict.level == SafetyLevel.BLOCK
    assert _decision(tool, site) == Decision.DENY


def test_a_search_is_encoded_and_goes_to_the_right_site() -> None:
    opened: list[str] = []
    tool = _tool(opened)
    result = asyncio.run(
        tool.run(OpenSiteArgs(site="youtube", search="lofi & chill/music"))
    )
    assert result.ok
    assert opened == [
        "https://www.youtube.com/results?search_query=lofi+%26+chill%2Fmusic"
    ]
    assert _decision(tool, "youtube", "lofi") == Decision.ALLOW


def test_a_search_on_a_site_without_a_search_page_is_an_error_not_a_guess() -> None:
    result = asyncio.run(_tool().run(OpenSiteArgs(site="gmail", search="x")))
    assert not result.ok and "search" in (result.error or "")
    unknown = asyncio.run(_tool().run(OpenSiteArgs(site="notasite")))
    assert not unknown.ok and "youtube" in (unknown.error or "")


def test_the_users_own_shortcuts_and_trusted_domains_work() -> None:
    tool = _tool(
        sites={"wiki": "https://wiki.example.org"}, trusted=["docs.example.net"]
    )
    assert _decision(tool, "wiki") == Decision.ALLOW
    assert _decision(tool, "https://docs.example.net/guide") == Decision.ALLOW
    assert _decision(tool, "https://other.example.net") == Decision.ASK


def test_no_browser_is_reported_not_hidden() -> None:
    tool = OpenSiteTool(opener=lambda url: False)
    result = asyncio.run(tool.run(OpenSiteArgs(site="youtube")))
    assert not result.ok and "browser" in (result.error or "")


@pytest.mark.parametrize(
    ("request_text", "args"),
    [
        ("open youtube", {"site": "youtube"}),
        ("Open YouTube.", {"site": "youtube"}),
        ("go to github", {"site": "github"}),
        ("search youtube for lofi music", {"site": "youtube", "search": "lofi music"}),
        ("play lofi hip hop on youtube", {"site": "youtube", "search": "lofi hip hop"}),
        (
            "look up rust lifetimes on stackoverflow",
            {"site": "stackoverflow", "search": "rust lifetimes"},
        ),
    ],
)
def test_spoken_site_requests_are_instant(request_text: str, args: dict) -> None:
    found = match_fast_path(request_text)
    assert found is not None and found.tool == "open_site" and found.args == args


@pytest.mark.parametrize(
    "request_text",
    [
        "open the pod bay doors",
        "play lofi on spotify",
        "find retry logic in src",
        "open github.com",
        "open youtube and delete my files",
    ],
)
def test_other_requests_are_left_to_the_model(request_text: str) -> None:
    found = match_fast_path(request_text)
    assert found is None or found.tool != "open_site"


def test_a_custom_site_name_can_be_spoken() -> None:
    assert match_fast_path("open wiki", sites={"wiki"}).args == {"site": "wiki"}
    assert match_fast_path("open wiki", sites=set()) is None


def test_the_sounds_are_valid_wav_files_of_the_right_length() -> None:
    for name, notes in earcons.SOUNDS.items():
        with wave.open(io.BytesIO(earcons.tone_wav(notes))) as wav:
            assert wav.getnchannels() == 1 and wav.getframerate() == earcons.RATE
            expected = sum(ms for _, ms in notes) / 1000
            assert abs(wav.getnframes() / earcons.RATE - expected) < 0.01, name


def test_sounds_are_written_once_and_played_with_what_is_there(tmp_path: Path) -> None:
    started: list[list[str]] = []
    ok = earcons.play(
        "wake",
        tmp_path,
        which=lambda p: "/usr/bin/paplay" if p == "paplay" else None,
        start=lambda cmd, **kw: started.append(cmd),
    )
    assert ok and started[0][0] == "/usr/bin/paplay" and Path(started[0][1]).is_file()
    assert not earcons.play("wake", tmp_path, which=lambda p: None)
    assert not earcons.play("nope", tmp_path, which=lambda p: "/x")

    def broken(cmd, **kw):
        raise OSError("no device")

    assert not earcons.play("done", tmp_path, which=lambda p: "/x", start=broken)


@pytest.fixture
def voice_env(tmp_path: Path, monkeypatch) -> Path:
    env = {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"}
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=tmp_path, check=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DUMBLEDORE_CONFIG_FILE", str(tmp_path / "none.toml"))
    monkeypatch.setenv("DUMBLEDORE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DUMBLEDORE_ALLOWED_ROOTS", str(tmp_path))
    monkeypatch.setenv("DUMBLEDORE_VOICE_SOUNDS", "false")

    def no_model(settings):
        raise AssertionError("the model must not be used")

    monkeypatch.setattr("dumbledore.cli._make_client", no_model)
    return tmp_path


def test_a_spoken_open_request_opens_the_site_with_no_model_and_no_keyboard(
    voice_env: Path, monkeypatch
) -> None:
    opened: list[str] = []
    monkeypatch.setattr(
        "dumbledore.tools.web._open_in_browser", lambda url: opened.append(url) or True
    )
    handler = cli._voice_handler(
        cli.load_settings(), cli.Console(), allow_actions=False
    )
    reply = handler("open YouTube")
    assert opened == ["https://www.youtube.com"]
    assert "Opened" in reply


def test_a_spoken_instant_request_is_answered_aloud_text(voice_env: Path) -> None:
    (voice_env / "notes.txt").write_text("buy milk\n")
    handler = cli._voice_handler(
        cli.load_settings(), cli.Console(), allow_actions=False
    )
    assert "buy milk" in handler("read notes.txt")
    assert "notes.txt" in handler("what files are in this folder")


def test_an_address_the_user_never_trusted_is_not_opened_by_a_spoken_request(
    voice_env: Path, monkeypatch
) -> None:
    opened: list[str] = []
    monkeypatch.setattr(
        "dumbledore.tools.web._open_in_browser", lambda url: opened.append(url) or True
    )
    handler = cli._voice_handler(
        cli.load_settings(), cli.Console(), allow_actions=False
    )
    handler("open evil.example")
    # A full link is not an instant request: it goes to the model, which the guard here
    # refuses, so nothing can have been opened without that detour and its question.
    with pytest.raises(AssertionError, match="model must not be used"):
        handler("go to https://evil.example/login")
    assert opened == []


def test_the_voice_toolset_has_the_site_tool_but_not_the_shell(tmp_path: Path) -> None:
    from dumbledore.assembly import build_registry

    registry, _ = build_registry(Settings(data_dir=tmp_path), None, restricted=True)
    names = {t.name for t in registry.list_tools()}
    assert "open_site" in names and "run_command" not in names


def test_the_voice_service_unit_is_printed() -> None:
    out = CliRunner().invoke(cli.app, ["voice", "service"])
    assert out.exit_code == 0
    assert "ExecStart=" in out.stdout and "voice listen" in out.stdout
    assert "dumbledore-voice.service" in out.stdout
