from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

import pytest
from pydantic import BaseModel

from dumbledore.tools.base import Risk, Tool, ToolRegistry, ToolResult
from dumbledore.tools.builtin import (
    MAX_COMMAND_OUTPUT_CHARS,
    ListDirArgs,
    ListDirTool,
    ReadFileArgs,
    ReadFileTool,
    RunCommandArgs,
    RunCommandTool,
    register_builtin_tools,
)


class _DummyArgs(BaseModel):
    value: str


class _DummyTool(Tool[_DummyArgs]):
    name = "dummy"
    description = "Dummy tool."
    args_model = _DummyArgs
    risk = Risk.DRAFT

    async def run(self, args: _DummyArgs) -> ToolResult:
        return ToolResult(ok=True, output=args.value)


def test_registry_register_lookup_and_schemas() -> None:
    registry = ToolRegistry()
    tool = _DummyTool()
    registry.register(tool)

    assert registry.get("dummy") is tool
    assert registry.get("missing") is None
    assert registry.list_tools() == [tool]

    schemas = registry.schemas()
    assert len(schemas) == 1
    assert schemas[0]["name"] == "dummy"
    assert schemas[0]["risk"] == "draft"
    assert "value" in schemas[0]["parameters"]["properties"]

    with pytest.raises(ValueError, match="already registered"):
        registry.register(tool)


def test_register_builtin_tools() -> None:
    registry = register_builtin_tools(ToolRegistry())
    names = [t.name for t in registry.list_tools()]
    assert names[:3] == ["read_file", "list_dir", "run_command"]
    assert "write_file" not in names  # needs a data dir for backups
    assert "commit_message" not in names  # needs a model


def test_read_file_tool(tmp_path: Path) -> None:
    sample = tmp_path / "note.txt"
    sample.write_text("hello world", encoding="utf-8")

    tool = ReadFileTool(allowed_roots=[tmp_path])
    res = asyncio.run(tool.run(ReadFileArgs(path=str(sample))))
    assert res.ok is True
    assert res.output == "hello world"

    truncated = asyncio.run(tool.run(ReadFileArgs(path=str(sample), max_bytes=5)))
    assert truncated.ok is True
    assert truncated.output.startswith("hello")
    assert "[truncated at 5 bytes]" in truncated.output

    missing = asyncio.run(tool.run(ReadFileArgs(path=str(tmp_path / "nope.txt"))))
    assert missing.ok is False
    assert "File not found" in (missing.error or "")

    as_dir = asyncio.run(tool.run(ReadFileArgs(path=str(tmp_path))))
    assert as_dir.ok is False
    assert "Not a regular file" in (as_dir.error or "")


def test_list_dir_tool(tmp_path: Path) -> None:
    (tmp_path / "b.txt").write_text("b", encoding="utf-8")
    (tmp_path / "a_dir").mkdir()

    tool = ListDirTool(allowed_roots=[tmp_path])
    res = asyncio.run(tool.run(ListDirArgs(path=str(tmp_path))))
    assert res.ok is True
    assert res.output == "a_dir/\nb.txt"

    missing = asyncio.run(tool.run(ListDirArgs(path=str(tmp_path / "missing"))))
    assert missing.ok is False
    assert "Directory not found" in (missing.error or "")


def test_run_command_success_failure_timeout_and_hook(tmp_path: Path) -> None:
    tool = RunCommandTool()
    ok_res = asyncio.run(
        tool.run(
            RunCommandArgs(
                command=f'"{sys.executable}" -c "print(\'hi\')"',
                cwd=str(tmp_path),
            )
        )
    )
    assert ok_res.ok is True
    assert ok_res.output == "hi"

    fail_res = asyncio.run(
        tool.run(
            RunCommandArgs(command=f'"{sys.executable}" -c "import sys; sys.exit(3)"')
        )
    )
    assert fail_res.ok is False
    assert "exited with code 3" in (fail_res.error or "")

    timeout_res = asyncio.run(
        tool.run(
            RunCommandArgs(
                command=f'"{sys.executable}" -c "import time; time.sleep(2)"',
                timeout=0.1,
            )
        )
    )
    assert timeout_res.ok is False
    assert "timed out" in (timeout_res.error or "")

    blocked = asyncio.run(RunCommandTool().run(RunCommandArgs(command="rm -rf /")))
    assert blocked.ok is False
    assert "safety classifier" in (blocked.error or "")


def test_run_command_timeout_kills_process_group(tmp_path: Path) -> None:
    pid_file = tmp_path / "child.pid"
    script = (
        "import subprocess, sys, time; "
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        f"open({str(pid_file)!r}, 'w').write(str(p.pid)); "
        "time.sleep(30)"
    )
    tool = RunCommandTool()
    res = asyncio.run(
        tool.run(
            RunCommandArgs(
                command=f'"{sys.executable}" -c "{script}"',
                # Long enough for the child to start and write its pid on a busy
                # machine; 0.3 s sometimes was not.
                timeout=1.5,
            )
        )
    )
    assert res.ok is False
    assert "timed out" in (res.error or "")
    assert pid_file.exists()
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            break
        try:
            stat = Path(f"/proc/{child_pid}/stat").read_text(encoding="utf-8")
        except FileNotFoundError:
            break  # gone between the two checks
        if ") Z " in stat:
            break
        time.sleep(0.02)
    else:
        pytest.fail(f"Child process {child_pid} still alive after timeout")


def test_run_command_caps_large_output() -> None:
    total = MAX_COMMAND_OUTPUT_CHARS + 500
    cmd = f"\"{sys.executable}\" -c \"print('A' * 100 + 'B' * {total - 200} + 'Z' * 100)\""
    tool = RunCommandTool()
    res = asyncio.run(tool.run(RunCommandArgs(command=cmd)))
    assert res.ok is True
    assert res.output.startswith("A" * 100)
    assert res.output.endswith("Z" * 100)
    assert "[truncated 500 characters]" in res.output


def test_write_file_refuses_a_path_it_may_not_look_into(tmp_path: Path) -> None:
    from dumbledore.tools.files import WriteFileArgs, WriteFileTool

    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "secret.txt").write_text("x", encoding="utf-8")
    locked.chmod(0)
    try:
        if os.access(
            locked, os.X_OK
        ):  # running as root: the folder is not really locked
            pytest.skip("cannot lock a folder for this user")
        tool = WriteFileTool([tmp_path], tmp_path / "data")
        result = asyncio.run(
            tool.run(
                WriteFileArgs(
                    path=str(locked / "secret.txt"), content="y", overwrite=True
                )
            )
        )
    finally:
        locked.chmod(0o700)
    assert not result.ok
    assert "cannot be checked" in (result.error or "")
