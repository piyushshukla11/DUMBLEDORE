from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from dumbledore import cli
from dumbledore.agent.policy import Decision, decide
from dumbledore.cli import app
from dumbledore.llm import LLMClient
from dumbledore.safety.classifier import SafetyLevel, classify
from dumbledore.safety.display import clean, markup_safe
from dumbledore.tools.builtin import RunCommandArgs, RunCommandTool

runner = CliRunner()


# ---- what the user sees must be what will run ---------------------------------


def test_clean_makes_control_and_hidden_characters_visible() -> None:
    assert clean("a\x1b[2Jb") == "a\\x1b[2Jb"
    assert clean("x\x00y\x7fz") == "x\\x00y\\x7fz"
    assert clean("a" + chr(0x202E) + "b" + chr(0x200B) + "c") == r"a\u202eb\u200bc"
    assert clean("line\n\ttab") == "line\n\ttab"
    assert clean("plain text ünïcode") == "plain text ünïcode"


def test_markup_safe_defuses_rich_tags() -> None:
    from rich.console import Console

    hostile = "[black on black]rm -rf ~[/] and [/oops] [link=http://evil]click[/link]"
    console = Console(record=True, width=200, force_terminal=False)
    console.print(f"[bold]{markup_safe(hostile)}[/bold]")
    text = console.export_text()
    assert "rm -rf ~" in text and "[black on black]" in text and "[/oops]" in text


def model_replying(monkeypatch, replies: list[dict]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        content = json.dumps(replies.pop(0))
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


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "proj"
    root.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setenv("DUMBLEDORE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DUMBLEDORE_ALLOWED_ROOTS", str(root))
    monkeypatch.setenv("DUMBLEDORE_CONFIG_FILE", str(tmp_path / "none.toml"))
    return root


def test_approval_panel_shows_the_whole_hostile_command(env: Path, monkeypatch) -> None:
    command = "echo hi [black on black]; touch /tmp/hidden[/] \x1b[2J"
    model_replying(
        monkeypatch,
        [{"tool": "run_command", "args": {"command": command}}, {"answer": "done"}],
    )
    res = runner.invoke(app, ["ask", "go"], input="n\n")
    assert res.exit_code == 0
    assert "[black on black]; touch /tmp/hidden[/]" in res.stdout.replace("\n", "")
    assert "\x1b[2J" not in res.stdout  # the escape code is shown as text, not obeyed
    assert "\\x1b[2J" in res.stdout.replace("\n", "")


def test_a_model_answer_with_markup_or_escape_codes_cannot_crash_or_redraw(
    env: Path, monkeypatch
) -> None:
    model_replying(
        monkeypatch, [{"answer": "see [/tmp/x] and [red]loud[/red]\x1b[31m end"}]
    )
    res = runner.invoke(app, ["ask", "hi"])
    assert res.exit_code == 0
    assert "[/tmp/x]" in res.stdout and "[red]loud[/red]" in res.stdout
    assert "\x1b[31m" not in res.stdout


def test_find_snippets_from_files_cannot_inject_markup(env: Path, monkeypatch) -> None:
    (env / "notes.txt").write_text(
        "deploy key [/bold] is [link=http://evil]here[/link]\n"
    )

    async def no_embeddings(*args, **kwargs):
        return None

    monkeypatch.setattr("dumbledore.cli.ollama_embed_texts", no_embeddings)
    assert runner.invoke(app, ["index", "add", "."]).exit_code == 0
    res = runner.invoke(app, ["find", "deploy"])
    assert res.exit_code == 0 and "[/bold]" in res.stdout


def test_error_messages_with_square_brackets_do_not_crash(
    env: Path, monkeypatch
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="oops [/not a tag] [bold")

    monkeypatch.setattr(
        cli,
        "_make_client",
        lambda s: LLMClient(
            s.base_url, s.model, transport=httpx.MockTransport(handler)
        ),
    )
    res = runner.invoke(app, ["ask", "hi"])
    assert res.exit_code == 1 and "[/not a tag]" in res.stdout


# ---- run_command: the working folder is part of the safety decision -----------


def tool_for(root: Path) -> RunCommandTool:
    return RunCommandTool(allowed_roots=[root])


def test_cwd_outside_the_allowed_folders_is_blocked(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    outside = tmp_path / "other"
    outside.mkdir()
    (outside / "passwd").write_text("root:x:0:0\n")
    tool = tool_for(root)
    args = RunCommandArgs(command="cat passwd", cwd=str(outside))
    verdict = tool.assess(args)
    assert verdict.level == SafetyLevel.BLOCK and "Working folder" in verdict.reasons[0]
    assert decide(tool, args, auto_run_safe=True) == Decision.DENY
    result = asyncio.run(tool.run(args))
    assert not result.ok and "root:x" not in result.output


def test_cwd_inside_the_allowed_folders_works(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    (root / "sub").mkdir(parents=True)
    (root / "sub" / "a.txt").write_text("hello\n")
    tool = tool_for(root)
    args = RunCommandArgs(command="cat a.txt", cwd=str(root / "sub"))
    assert tool.assess(args).level == SafetyLevel.SAFE
    result = asyncio.run(tool.run(args))
    assert result.ok and "hello" in result.output


def test_relative_paths_are_judged_from_the_working_folder(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    (root / "sub").mkdir(parents=True)
    assert (
        classify("cat ../../x", allowed_roots=[root], cwd=root / "sub").level
        == SafetyLevel.ASK
    )
    assert (
        classify("cat ../a.txt", allowed_roots=[root], cwd=root / "sub").level
        == SafetyLevel.SAFE
    )


def test_a_symlink_that_leaves_the_project_needs_approval(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    outside = tmp_path / "private.txt"
    outside.write_text("secret\n")
    (root / "shortcut").symlink_to(outside)
    (root / "plain.txt").write_text("fine\n")
    assert (
        classify("cat shortcut", allowed_roots=[root], cwd=root).level
        == SafetyLevel.ASK
    )
    assert (
        classify("cat plain.txt", allowed_roots=[root], cwd=root).level
        == SafetyLevel.SAFE
    )


def test_without_a_cwd_the_command_never_starts_outside_the_roots(
    tmp_path: Path, monkeypatch
) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "here.txt").write_text("in the project\n")
    monkeypatch.chdir(tmp_path)  # the user is somewhere else
    tool = tool_for(root)
    args = RunCommandArgs(command="cat here.txt")
    assert tool.assess(args).level == SafetyLevel.SAFE
    assert "in the project" in asyncio.run(tool.run(args)).output


def test_no_allowed_roots_means_no_commands(tmp_path: Path) -> None:
    tool = RunCommandTool(allowed_roots=[])
    assert tool.assess(RunCommandArgs(command="ls")).level == SafetyLevel.BLOCK
