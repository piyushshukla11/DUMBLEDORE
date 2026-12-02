from __future__ import annotations

import asyncio
import os
import stat
import sys
from pathlib import Path

import pytest

from dumbledore.agent.policy import Decision, decide
from dumbledore.store.action_log import ActionLog
from dumbledore.tools import code as code_module
from dumbledore.tools.base import ToolRegistry
from dumbledore.tools.builtin import register_builtin_tools
from dumbledore.tools.code import (
    ApplyPatchArgs,
    ApplyPatchTool,
    Edit,
    PatchError,
    RepoMapArgs,
    RepoMapTool,
    RunTestsArgs,
    RunTestsTool,
    apply_edits,
    build_repo_map,
    detect_test_command,
    unified_diff,
)
from dumbledore.tools.files import undo_action
from dumbledore.voice.session import voice_registry


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def proj(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    root.mkdir()
    return root


# ---- repo map -----------------------------------------------------------------


def test_python_symbols_with_signatures_and_methods(proj: Path) -> None:
    (proj / "app.py").write_text(
        "class Greeter:\n    def hello(self, name: str) -> str:\n        return name\n"
        "    async def later(self):\n        pass\n\n"
        "def helper(a, b=2):\n    return a\n\nasync def fetch(url):\n    return url\n"
    )
    out = build_repo_map(proj, [proj])
    assert "app.py" in out
    assert "class Greeter (line 1)" in out
    assert "  def hello(self, name: str) (line 2)" in out
    assert "  async def later(self) (line 4)" in out
    assert (
        "def helper(a, b=2) (line 7)" in out and "async def fetch(url) (line 10)" in out
    )


def test_other_languages(proj: Path) -> None:
    (proj / "a.ts").write_text(
        "export interface User {}\nexport async function load() {}\nclass Repo {}\n"
    )
    (proj / "b.go").write_text(
        "package b\nfunc Run() {}\nfunc (s *S) Stop() {}\ntype Server struct {}\n"
    )
    (proj / "c.rs").write_text("pub fn go() {}\nstruct Item;\nimpl Item {}\n")
    (proj / "d.kt").write_text("class Foo\nfun bar() {}\n")
    out = build_repo_map(proj, [proj])
    for expected in (
        "interface User", "function load", "class Repo", "func Run", "func Stop",
        "type Server", "fn go", "struct Item", "impl Item", "class Foo", "fun bar",
    ):  # fmt: skip
        assert expected in out, expected


def test_skips_noise_secrets_symlinks_and_broken_files(
    proj: Path, tmp_path: Path
) -> None:
    for folder in ("node_modules", ".git", ".venv", "__pycache__"):
        (proj / folder).mkdir()
        (proj / folder / "x.py").write_text("def hidden(): pass\n")
    (proj / "secrets.py").write_text("def leak(): pass\n")
    outside = tmp_path / "outside.py"
    outside.write_text("def outside(): pass\n")
    (proj / "link.py").symlink_to(outside)
    (proj / "broken.py").write_text("def (:\n")
    (proj / "ok.py").write_text("def fine(): pass\n")
    out = build_repo_map(proj, [proj])
    assert "fine" in out
    for absent in ("hidden", "leak", "outside", "broken"):
        assert absent not in out


def test_large_files_and_output_cap(proj: Path, monkeypatch) -> None:
    (proj / "big.py").write_text("def x(): pass\n" + "#" * 500)
    monkeypatch.setattr(code_module, "MAX_FILE_BYTES", 100)
    assert "skipped" in build_repo_map(proj, [proj])
    monkeypatch.setattr(code_module, "MAX_FILE_BYTES", 400_000)
    for i in range(60):
        (proj / f"m{i}.py").write_text(
            "\n".join(f"def func_{i}_{j}(): pass" for j in range(30))
        )
    out = build_repo_map(proj, [proj], max_chars=1500)
    assert "cut short" in out and len(out) < 2200


def test_repo_map_tool_rules(proj: Path, tmp_path: Path) -> None:
    (proj / "a.py").write_text("def a(): pass\n")
    tool = RepoMapTool([proj])
    assert "def a()" in run(tool.run(RepoMapArgs(path=str(proj)))).output
    assert not run(tool.run(RepoMapArgs(path=str(tmp_path)))).ok
    assert not run(tool.run(RepoMapArgs(path=str(proj / "a.py")))).ok
    assert tool.risk.value == "read"


def test_empty_project(proj: Path) -> None:
    assert "No source files" in build_repo_map(proj, [proj])


# ---- edits ----------------------------------------------------------------------


def test_apply_edits_rules() -> None:
    text = "alpha\nbeta\ngamma\n"
    assert apply_edits(text, [Edit(old="beta", new="BETA")]) == "alpha\nBETA\ngamma\n"
    assert (
        apply_edits(text, [Edit(old="alpha", new="a"), Edit(old="a\nbeta", new="x")])
        == "x\ngamma\n"
    )
    with pytest.raises(PatchError, match="not found"):
        apply_edits(text, [Edit(old="delta", new="d")])
    with pytest.raises(PatchError, match="appears 2 times"):
        apply_edits("x x", [Edit(old="x", new="y")])
    with pytest.raises(PatchError, match="Edit 2"):
        apply_edits(text, [Edit(old="alpha", new="a"), Edit(old="zzz", new="y")])


def test_diff_is_readable_and_clean() -> None:
    diff = unified_diff("f.py", "a\nb\n", "a\nB \x1b[2J\n")
    assert "-b" in diff and "+B" in diff and "\x1b" not in diff
    assert unified_diff("f.py", "a\n", "x\n" * 5000).endswith("[diff cut short]")


# ---- the patch tool ---------------------------------------------------------------


def patch_tool(proj: Path, tmp_path: Path) -> ApplyPatchTool:
    return ApplyPatchTool([proj], tmp_path / "data")


def test_patch_applies_keeps_mode_and_always_asks(proj: Path, tmp_path: Path) -> None:
    target = proj / "m.py"
    target.write_text("def f():\n    return 1\n")
    target.chmod(0o755)
    tool = patch_tool(proj, tmp_path)
    args = ApplyPatchArgs(
        path=str(target), edits=[Edit(old="return 1", new="return 2")]
    )
    assert decide(tool, args, auto_run_safe=True) == Decision.ASK
    result = run(tool.run(args))
    assert result.ok and target.read_text() == "def f():\n    return 2\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o755


def test_the_approval_shows_the_real_diff(proj: Path, tmp_path: Path) -> None:
    target = proj / "m.py"
    target.write_text("x = 1\ny = 2\n")
    tool = patch_tool(proj, tmp_path)
    warning = tool.warning(
        ApplyPatchArgs(path=str(target), edits=[Edit(old="y = 2", new="y = 3")])
    )
    assert warning and "-y = 2" in warning and "+y = 3" in warning
    bad = tool.warning(
        ApplyPatchArgs(path=str(target), edits=[Edit(old="nope", new="x")])
    )
    assert bad and "will not apply" in bad
    assert target.read_text() == "x = 1\ny = 2\n"  # showing the diff changed nothing


def test_a_patch_can_be_undone(proj: Path, tmp_path: Path) -> None:
    target = proj / "m.py"
    target.write_text("one\ntwo\n")
    tool = patch_tool(proj, tmp_path)
    result = run(
        tool.run(ApplyPatchArgs(path=str(target), edits=[Edit(old="two", new="2")]))
    )
    log = ActionLog(tmp_path / "data")
    action = log.record(
        tool="apply_patch",
        args={},
        risk="write",
        decision="ask",
        approved=True,
        ok=True,
        undo=result.undo,
    )
    undo_action(log, action, [proj])
    assert target.read_text() == "one\ntwo\n"


def test_patch_refuses_what_write_file_refuses(proj: Path, tmp_path: Path) -> None:
    tool = patch_tool(proj, tmp_path)
    edit = [Edit(old="a", new="b")]
    secret = proj / ".env"
    secret.write_text("a=1")
    outside = tmp_path / "out.txt"
    outside.write_text("a")
    link = proj / "link.txt"
    link.symlink_to(outside)
    for path in (secret, outside, link, proj / "missing.txt", proj):
        assert not run(tool.run(ApplyPatchArgs(path=str(path), edits=edit))).ok, path
    assert outside.read_text() == "a" and secret.read_text() == "a=1"
    data_file = tmp_path / "data" / "x.txt"
    data_file.parent.mkdir()
    data_file.write_text("a")
    wide = ApplyPatchTool([tmp_path], tmp_path / "data")
    assert not run(wide.run(ApplyPatchArgs(path=str(data_file), edits=edit))).ok


def test_patch_failures_change_nothing(proj: Path, tmp_path: Path) -> None:
    target = proj / "m.txt"
    target.write_text("a a\n")
    tool = patch_tool(proj, tmp_path)
    for edits in (
        [Edit(old="a", new="b")],
        [Edit(old="zzz", new="b")],
        [Edit(old="a a", new="a a")],
    ):
        assert not run(tool.run(ApplyPatchArgs(path=str(target), edits=edits))).ok
    assert target.read_text() == "a a\n"
    target.write_bytes(b"\xff\xfe binary")
    assert not run(
        tool.run(ApplyPatchArgs(path=str(target), edits=[Edit(old="x", new="y")]))
    ).ok


def test_windows_line_endings_survive(proj: Path, tmp_path: Path) -> None:
    target = proj / "w.txt"
    target.write_bytes(b"one\r\ntwo\r\n")
    tool = patch_tool(proj, tmp_path)
    result = run(
        tool.run(ApplyPatchArgs(path=str(target), edits=[Edit(old="two", new="2")]))
    )
    assert result.ok and target.read_bytes() == b"one\r\n2\r\n"


def test_too_many_edits_is_rejected_up_front() -> None:
    with pytest.raises(ValueError):
        ApplyPatchArgs(path="x", edits=[Edit(old="a", new="b")] * 21)


# ---- running tests ------------------------------------------------------------------


def command(*parts: str) -> str:
    import shlex

    return " ".join(shlex.quote(p) for p in parts)


def test_run_tests_pass_and_fail(proj: Path) -> None:
    ok = RunTestsTool([proj], command(sys.executable, "-c", "print('3 passed')", "--"))
    result = run(ok.run(RunTestsArgs()))
    assert result.ok and "3 passed" in result.output
    bad = RunTestsTool(
        [proj],
        command(sys.executable, "-c", "import sys; print('boom'); sys.exit(2)", "--"),
    )
    failed = run(bad.run(RunTestsArgs()))
    assert (
        not failed.ok
        and "boom" in failed.output
        and "exit code 2" in (failed.error or "")
    )


def test_run_tests_always_asks_and_shows_the_command(proj: Path) -> None:
    tool = RunTestsTool([proj], "python3 -m pytest -q")
    assert decide(tool, RunTestsArgs(), auto_run_safe=True) == Decision.ASK
    assert "python3 -m pytest -q" in (tool.warning(RunTestsArgs()) or "")


def test_the_command_is_never_run_through_a_shell(proj: Path) -> None:
    marker = proj / "pwned"
    tool = RunTestsTool([proj], f"echo hi; touch {marker}")
    run(tool.run(RunTestsArgs()))
    assert not marker.exists()


def test_a_target_must_be_inside_the_project(proj: Path, tmp_path: Path) -> None:
    tool = RunTestsTool([proj], command(sys.executable, "-c", "print('ran')", "--"))
    assert not run(tool.run(RunTestsArgs(target=str(tmp_path)))).ok
    (proj / "t.py").write_text("")
    assert run(tool.run(RunTestsArgs(target=str(proj / "t.py")))).ok


def test_detection(proj: Path) -> None:
    assert detect_test_command(proj) is None
    (proj / "pyproject.toml").write_text("")
    assert detect_test_command(proj)[:3] == ["python3", "-m", "pytest"]  # type: ignore[index]
    other = proj.parent / "go"
    other.mkdir()
    (other / "go.mod").write_text("")
    assert detect_test_command(other) == ["go", "test", "./..."]
    unknown = RunTestsTool(
        [other.parent / "nowhere"] if False else [proj.parent / "empty"], None
    )
    (proj.parent / "empty").mkdir()
    result = run(unknown.run(RunTestsArgs()))
    assert not result.ok and "DUMBLEDORE_TEST_COMMAND" in (result.error or "")


def test_timeout_and_output_limits(proj: Path, monkeypatch) -> None:
    monkeypatch.setattr(code_module, "TEST_TIMEOUT", 0.3)
    slow = RunTestsTool(
        [proj], command(sys.executable, "-c", "import time; time.sleep(5)", "--")
    )
    assert "timed out" in (run(slow.run(RunTestsArgs())).error or "")
    monkeypatch.setattr(code_module, "TEST_TIMEOUT", 30.0)
    monkeypatch.setattr(code_module, "MAX_TEST_OUTPUT", 400)
    noisy = RunTestsTool(
        [proj], command(sys.executable, "-c", "print('x'*5000); print('THE END')", "--")
    )
    result = run(noisy.run(RunTestsArgs()))
    assert (
        len(result.output) < 600
        and "THE END" in result.output
        and "left out" in result.output
    )


def test_test_output_is_redacted(proj: Path) -> None:
    secret = "ghp_" + "z" * 30
    tool = RunTestsTool(
        [proj], command(sys.executable, "-c", f"print('token {secret}')", "--")
    )
    assert secret not in run(tool.run(RunTestsArgs())).output


def test_registration_and_restricted_front_ends(proj: Path, tmp_path: Path) -> None:
    registry = register_builtin_tools(
        ToolRegistry(),
        allowed_roots=[proj],
        data_dir=tmp_path / "data",
        test_command="pytest -q",
    )
    names = {t.name for t in registry.list_tools()}
    assert {"repo_map", "apply_patch", "run_tests"} <= names
    restricted = {t.name for t in voice_registry(registry).list_tools()}
    assert "run_tests" not in restricted and "repo_map" in restricted
    assert "run_tests" in {
        t.name for t in voice_registry(registry, allow_actions=True).list_tools()
    }


def test_environment_is_not_modified(proj: Path) -> None:
    before = dict(os.environ)
    run(
        RunTestsTool([proj], command(sys.executable, "-c", "pass", "--")).run(
            RunTestsArgs()
        )
    )
    assert dict(os.environ) == before
