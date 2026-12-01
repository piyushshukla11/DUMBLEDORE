from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from dumbledore import cli
from dumbledore.cli import app
from dumbledore.llm import LLMClient
from dumbledore.plugins.state import PluginState, sha256_of
from dumbledore.plugins.template import render

runner = CliRunner()


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "proj"
    root.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setenv("DUMBLEDORE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DUMBLEDORE_PLUGINS_DIR", str(tmp_path / "plugins"))
    monkeypatch.setenv("DUMBLEDORE_ALLOWED_ROOTS", str(root))
    monkeypatch.setenv("DUMBLEDORE_CONFIG_FILE", str(tmp_path / "none.toml"))
    return tmp_path


def test_list_when_empty(env: Path) -> None:
    out = runner.invoke(app, ["plugin", "list"]).stdout
    assert "No plugins" in out and "plugin new" in out


def test_new_enable_list_disable_cycle(env: Path) -> None:
    assert runner.invoke(app, ["plugin", "new", "wc"]).exit_code == 0
    assert (env / "plugins" / "wc.py").is_file()
    again = runner.invoke(app, ["plugin", "new", "wc"])
    assert again.exit_code == 1 and "already exists" in again.stdout
    assert "[disabled]" in runner.invoke(app, ["plugin", "list"]).stdout

    shown = runner.invoke(app, ["plugin", "show", "wc"]).stdout
    assert "class WordCount" in shown

    declined = runner.invoke(app, ["plugin", "enable", "wc"], input="n\n")
    assert (
        declined.exit_code == 1
        and "runs with your user's permissions" in declined.stdout
    )
    assert PluginState(env / "data").load() == {}

    ok = runner.invoke(app, ["plugin", "enable", "wc", "--yes"])
    assert ok.exit_code == 0 and "wc__<tool>" in ok.stdout
    assert "[enabled]" in runner.invoke(app, ["plugin", "list"]).stdout

    (env / "plugins" / "wc.py").write_text(render("wc") + "# edit\n")
    assert "[changed]" in runner.invoke(app, ["plugin", "list"]).stdout

    assert runner.invoke(app, ["plugin", "disable", "wc"]).exit_code == 0
    assert runner.invoke(app, ["plugin", "disable", "wc"]).exit_code == 1


def test_bad_names_and_missing_files(env: Path) -> None:
    for args in (
        ["new", "../x"],
        ["enable", "nope", "--yes"],
        ["show", "nope"],
        ["new", "Bad"],
    ):
        assert runner.invoke(app, ["plugin", *args]).exit_code == 1


def test_enable_refuses_unsafe_files(env: Path) -> None:
    runner.invoke(app, ["plugin", "new", "wc"])
    (env / "plugins" / "wc.py").chmod(0o666)
    res = runner.invoke(app, ["plugin", "enable", "wc", "--yes"])
    assert res.exit_code == 1 and "other users" in res.stdout
    assert PluginState(env / "data").load() == {}


def test_template_plugin_really_works(env: Path) -> None:
    runner.invoke(app, ["plugin", "new", "wc"])
    runner.invoke(app, ["plugin", "enable", "wc", "--yes", "--auto-read"])
    (env / "proj" / "notes.txt").write_text("one two three four")
    (env / "outside.txt").write_text("secret words here")

    from dumbledore.plugins.loader import load_plugin

    state = PluginState(env / "data")
    (tool,) = load_plugin(
        env / "plugins",
        "wc",
        state,
        allowed_roots=[env / "proj"],
        data_dir=env / "data",
    )
    ok = asyncio.run(tool.run(tool.args_model(path=str(env / "proj" / "notes.txt"))))
    assert ok.ok and "4 words" in ok.output
    blocked = asyncio.run(tool.run(tool.args_model(path=str(env / "outside.txt"))))
    assert not blocked.ok and "outside allowed" in (blocked.error or "")


def test_agent_sees_plugin_tools_and_asks_first(env: Path, monkeypatch) -> None:
    runner.invoke(app, ["plugin", "new", "wc"])
    runner.invoke(app, ["plugin", "enable", "wc", "--yes"])
    (env / "proj" / "n.txt").write_text("a b c")
    prompts: list[str] = []
    last: list[str] = []
    replies = [
        {"tool": "wc__word_count", "args": {"path": "n.txt"}},
        {"answer": "done"},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)["messages"]
        prompts.append(body[0]["content"])
        last.append(body[-1]["content"])
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(replies.pop(0))}}]},
        )

    monkeypatch.setattr(
        cli,
        "_make_client",
        lambda s: LLMClient(
            s.base_url, s.model, transport=httpx.MockTransport(handler)
        ),
    )
    res = runner.invoke(app, ["ask", "count words"], input="y\n")
    assert res.exit_code == 0
    assert '"name": "wc__word_count"' in prompts[0]
    assert "Plugin 'wc'" in res.stdout and "Run this action?" in res.stdout
    assert "3 words" in last[1]


def test_changed_plugin_is_skipped_with_a_message(env: Path, monkeypatch) -> None:
    runner.invoke(app, ["plugin", "new", "wc"])
    runner.invoke(app, ["plugin", "enable", "wc", "--yes"])
    path = env / "plugins" / "wc.py"
    assert sha256_of(path)
    path.write_text(path.read_text() + "\n# tampered\n")

    def handler(request: httpx.Request) -> httpx.Response:
        content = json.dumps({"answer": "hi"})
        return httpx.Response(
            200, json={"choices": [{"message": {"content": content}}]}
        )

    monkeypatch.setattr(
        cli,
        "_make_client",
        lambda s: LLMClient(
            s.base_url, s.model, transport=httpx.MockTransport(handler)
        ),
    )
    res = runner.invoke(app, ["ask", "hello"])
    assert (
        res.exit_code == 0
        and "Plugin wc skipped" in res.stdout
        and "changed since" in res.stdout
    )
