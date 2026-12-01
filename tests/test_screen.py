from __future__ import annotations

import asyncio
import base64
import json
import os
import stat
import time
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from dumbledore.cli import app
from dumbledore.desktop import capture as cap
from dumbledore.desktop.capture import (
    CaptureError,
    Region,
    build_command,
    capture_screen,
    clean_captures,
    detect_backend,
)
from dumbledore.desktop.vision import describe_image
from dumbledore.llm import LLMClient, LLMError, is_local_url
from dumbledore.tools.base import ToolRegistry
from dumbledore.tools.builtin import register_builtin_tools
from dumbledore.tools.screen import LookAtScreenArgs, LookAtScreenTool

runner = CliRunner()
PNG = b"\x89PNG\r\n\x1a\nfake"


def test_region_parse() -> None:
    assert Region.parse("10,20,300,200") == Region(10, 20, 300, 200)


@pytest.mark.parametrize(
    "bad", ["", "1,2,3", "a,b,c,d", "-1,0,5,5", "0,0,0,5", "0,0,5,99999", "1,2,3,4;ls"]
)
def test_region_rejects(bad: str) -> None:
    with pytest.raises(CaptureError):
        Region.parse(bad)


def test_backend_choice() -> None:
    has = {"grim", "scrot"}
    which = lambda n: f"/usr/bin/{n}" if n in has else None
    assert detect_backend({"WAYLAND_DISPLAY": "w"}, which) == "grim"
    assert detect_backend({"DISPLAY": ":0"}, which) == "scrot"
    with pytest.raises(CaptureError, match="grim"):
        detect_backend({"WAYLAND_DISPLAY": "w"}, lambda n: None)
    with pytest.raises(CaptureError, match="X11"):
        detect_backend({"DISPLAY": ":0"}, lambda n: None)
    with pytest.raises(CaptureError, match="graphical"):
        detect_backend({}, which)


def test_build_commands_are_argument_lists() -> None:
    out = Path("/tmp/x.png")
    r = Region(1, 2, 30, 40)
    assert build_command("grim", out, r, 0.5) == [
        "grim", "-s", "0.5", "-g", "1,2 30x40", "/tmp/x.png",
    ]  # fmt: skip
    assert build_command("maim", out, r)[-2:] == ["30x40+1+2", "/tmp/x.png"]
    assert "1,2,30,40" in build_command("scrot", out, r)
    assert "30x40+1+2" in build_command("import", out, r)
    assert build_command("grim", out) == ["grim", "/tmp/x.png"]
    with pytest.raises(CaptureError):
        build_command("evil", out)


def _fake_backend(monkeypatch: pytest.MonkeyPatch, script: str) -> None:
    def fake(backend: str, out: Path, region=None, scale=None) -> list[str]:
        return ["sh", "-c", script, "sh", str(out)]

    monkeypatch.setattr(cap, "build_command", fake)


def test_capture_creates_private_file(tmp_path: Path, monkeypatch) -> None:
    _fake_backend(monkeypatch, 'printf PNGDATA > "$1"')
    path = asyncio.run(capture_screen(tmp_path / "caps", backend="grim"))
    assert path.read_bytes() == b"PNGDATA"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


def test_capture_failure_and_empty_output(tmp_path: Path, monkeypatch) -> None:
    _fake_backend(monkeypatch, "echo no display >&2; exit 1")
    with pytest.raises(CaptureError, match="no display"):
        asyncio.run(capture_screen(tmp_path / "c", backend="grim"))
    _fake_backend(monkeypatch, 'true > "$1"')
    with pytest.raises(CaptureError, match="no image"):
        asyncio.run(capture_screen(tmp_path / "c", backend="grim"))
    assert list((tmp_path / "c").glob("screen-*")) == []


def test_capture_too_large(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(cap, "MAX_IMAGE_BYTES", 5)
    _fake_backend(monkeypatch, 'printf 0123456789 > "$1"')
    with pytest.raises(CaptureError, match="too large"):
        asyncio.run(capture_screen(tmp_path / "c", backend="grim"))
    assert list((tmp_path / "c").glob("screen-*")) == []


def test_capture_timeout(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(cap, "CAPTURE_TIMEOUT", 0.3)
    _fake_backend(monkeypatch, "sleep 5")
    with pytest.raises(CaptureError, match="timed out"):
        asyncio.run(capture_screen(tmp_path / "c", backend="grim"))


def test_clean_only_removes_old_screenshots(tmp_path: Path) -> None:
    old = tmp_path / "screen-1-aaa.png"
    new = tmp_path / "screen-2-bbb.png"
    other = tmp_path / "notes.txt"
    for f in (old, new, other):
        f.write_text("x")
    os.utime(old, (time.time() - 90_000,) * 2)
    assert clean_captures(tmp_path) == 1
    assert not old.exists() and new.exists() and other.exists()
    assert clean_captures(tmp_path, max_age=-1) == 1


def test_is_local_url() -> None:
    assert is_local_url("http://localhost:11434/v1")
    assert is_local_url("http://127.0.0.1:11434/v1")
    assert is_local_url("http://[::1]:11434/v1")
    assert not is_local_url("https://api.example.com/v1")
    assert not is_local_url("http://localhost.evil.com/v1")
    assert not is_local_url("http://192.168.1.5:11434/v1")


def _client(handler, base_url="http://localhost:11434/v1") -> LLMClient:
    return LLMClient(
        base_url=base_url, model="m", transport=httpx.MockTransport(handler)
    )


def test_chat_with_image_payload() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "a terminal"}}]}
        )

    out = asyncio.run(
        _client(handler).chat_with_image("what?", PNG, system="s", model="vis")
    )
    assert out == "a terminal" and seen["model"] == "vis"
    parts = seen["messages"][1]["content"]
    assert parts[0] == {"type": "text", "text": "what?"}
    url = parts[1]["image_url"]["url"]
    assert base64.b64decode(url.split(",", 1)[1]) == PNG


def test_remote_server_never_gets_screenshots() -> None:
    called = []

    def handler(request: httpx.Request) -> httpx.Response:
        called.append(1)
        return httpx.Response(200, json={})

    client = _client(handler, "https://api.example.com/v1")
    with pytest.raises(LLMError, match="non-local"):
        asyncio.run(client.chat_with_image("x", PNG))
    assert called == []


def test_describe_redacts_secrets(tmp_path: Path) -> None:
    secret = "ghp_" + "z" * 30

    class V:
        async def chat_with_image(self, prompt, image, *, system=None, model=None):
            return f"A terminal showing token {secret}"

    img = tmp_path / "s.png"
    img.write_bytes(PNG)
    out = asyncio.run(describe_image(V(), img))
    assert secret not in out


class RecVision:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    async def chat_with_image(self, prompt, image, *, system=None, model=None):
        self.calls.append((prompt, model))
        return "an editor"


def test_tool_deletes_screenshot_unless_kept(tmp_path: Path, monkeypatch) -> None:
    _fake_backend(monkeypatch, 'printf PNG > "$1"')
    monkeypatch.setattr(cap, "detect_backend", lambda: "grim")
    vision = RecVision()
    tool = LookAtScreenTool(vision, tmp_path, "vis-model")
    res = asyncio.run(tool.run(LookAtScreenArgs(question="what app?")))
    assert res.ok and res.output == "an editor"
    assert vision.calls == [("what app?", "vis-model")]
    assert list((tmp_path / "captures").glob("screen-*")) == []
    asyncio.run(tool.run(LookAtScreenArgs(keep=True)))
    assert len(list((tmp_path / "captures").glob("screen-*"))) == 1


def test_tool_reports_failures(tmp_path: Path, monkeypatch) -> None:
    _fake_backend(monkeypatch, "exit 3")
    monkeypatch.setattr(cap, "detect_backend", lambda: "grim")
    tool = LookAtScreenTool(RecVision(), tmp_path, "m")
    assert not asyncio.run(tool.run(LookAtScreenArgs())).ok
    assert not asyncio.run(tool.run(LookAtScreenArgs(region="bad"))).ok


def test_tool_always_asks_and_is_opt_in(tmp_path: Path) -> None:
    assert LookAtScreenTool.risk.value == "write"
    off = register_builtin_tools(
        ToolRegistry(), allowed_roots=[tmp_path], data_dir=tmp_path, llm=RecVision()
    )
    assert off.get("look_at_screen") is None
    on = register_builtin_tools(
        ToolRegistry(),
        allowed_roots=[tmp_path],
        data_dir=tmp_path,
        llm=RecVision(),
        screen_capture=True,
    )
    assert on.get("look_at_screen") is not None


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("DUMBLEDORE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DUMBLEDORE_CONFIG_FILE", str(tmp_path / "none.toml"))
    monkeypatch.delenv("DUMBLEDORE_SCREEN_CAPTURE", raising=False)
    return tmp_path


def test_cli_is_off_by_default(env: Path) -> None:
    for args in (["capture"], ["describe"]):
        res = runner.invoke(app, ["screen", *args])
        assert res.exit_code == 1 and "off" in res.stdout
    assert not (env / "data" / "captures").exists()


def test_cli_status(env: Path, monkeypatch) -> None:
    res = runner.invoke(app, ["screen", "status"])
    assert res.exit_code == 0 and "Screen capture: off" in res.stdout
    monkeypatch.setenv("DUMBLEDORE_SCREEN_CAPTURE", "true")
    assert "Screen capture: on" in runner.invoke(app, ["screen", "status"]).stdout


def test_cli_capture_and_clean(env: Path, monkeypatch) -> None:
    monkeypatch.setenv("DUMBLEDORE_SCREEN_CAPTURE", "true")
    _fake_backend(monkeypatch, 'printf PNG > "$1"')
    monkeypatch.setattr(cap, "detect_backend", lambda: "grim")
    res = runner.invoke(app, ["screen", "capture"])
    assert res.exit_code == 0 and "Saved" in res.stdout
    assert len(list((env / "data" / "captures").glob("screen-*"))) == 1
    assert "Removed 1" in runner.invoke(app, ["screen", "clean"]).stdout


def test_cli_describe(env: Path, monkeypatch) -> None:
    monkeypatch.setenv("DUMBLEDORE_SCREEN_CAPTURE", "true")
    _fake_backend(monkeypatch, 'printf PNG > "$1"')
    monkeypatch.setattr(cap, "detect_backend", lambda: "grim")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "a browser"}}]}
        )

    monkeypatch.setattr(
        "dumbledore.cli._make_client",
        lambda s: LLMClient(
            s.base_url, s.model, transport=httpx.MockTransport(handler)
        ),
    )
    res = runner.invoke(app, ["screen", "describe", "what is open?"])
    assert res.exit_code == 0 and "a browser" in res.stdout
    assert list((env / "data" / "captures").glob("screen-*")) == []


def test_cli_bad_region(env: Path, monkeypatch) -> None:
    monkeypatch.setenv("DUMBLEDORE_SCREEN_CAPTURE", "true")
    assert runner.invoke(app, ["screen", "capture", "--region", "1,2"]).exit_code == 1
