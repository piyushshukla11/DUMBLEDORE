from __future__ import annotations

import asyncio
import json
import sqlite3
import stat
from pathlib import Path

import pytest

from dumbledore.agent.loop import run_agent
from dumbledore.store.action_log import ActionLog, parse_since
from dumbledore.tools.base import ToolRegistry
from dumbledore.tools.builtin import register_builtin_tools
from dumbledore.tools.files import (
    MoveFileArgs,
    MoveFileTool,
    UndoError,
    WriteFileArgs,
    WriteFileTool,
    undo_action,
)


class ScriptedLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    async def chat(self, messages, *, response_schema=None, schema_name=None) -> str:
        return self._responses.pop(0)


def _call(tool: str, **args: object) -> str:
    return json.dumps({"tool": tool, "args": args})


def _answer() -> str:
    return json.dumps({"answer": "done"})


@pytest.fixture
def env(tmp_path: Path):
    root = tmp_path / "project"
    root.mkdir()
    data = tmp_path / "data"
    return root, data, ActionLog(data)


def _write(root: Path, data: Path, **kw: object):
    tool = WriteFileTool([root], data)
    return asyncio.run(tool.run(WriteFileArgs(**kw)))


def _move(root: Path, data: Path, **kw: object):
    tool = MoveFileTool([root], data)
    return asyncio.run(tool.run(MoveFileArgs(**kw)))


def _log_result(log: ActionLog, tool: str, result) -> int:
    return log.record(
        tool=tool,
        args={},
        risk="write",
        decision="ask",
        approved=True,
        ok=result.ok,
        summary=result.output,
        undo=result.undo,
    )


def test_db_and_backup_dir_are_private(env) -> None:
    _, data, log = env
    assert stat.S_IMODE(log.db_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(log.backup_dir.stat().st_mode) == 0o700


def test_record_redacts_secrets_and_shortens(env) -> None:
    _, _, log = env
    secret = "ghp_" + "a" * 30
    rid = log.record(
        tool="run_command",
        args={
            "command": f"curl -H 'Authorization: Bearer {secret}' x",
            "blob": "z" * 5000,
        },
        risk="write",
        decision="ask",
        approved=True,
        ok=True,
        summary=f"token={secret} " + "y" * 1000,
    )
    rec = log.get(rid)
    assert rec is not None
    assert secret not in rec.args_json
    assert secret not in rec.summary
    assert len(rec.summary) <= 200
    assert len(rec.args_json) < 1000


def test_log_is_append_only(env) -> None:
    _, _, log = env
    rid = log.record(
        tool="t", args={}, risk="read", decision="allow", approved=True, ok=True
    )
    conn = sqlite3.connect(log.db_path)
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("DELETE FROM actions WHERE id = ?", (rid,))
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("UPDATE actions SET summary = 'x' WHERE id = ?", (rid,))
    conn.close()
    assert log.mark_undone(rid) is True
    assert log.mark_undone(rid) is False


def test_list_filters(env) -> None:
    _, _, log = env
    for name in ("a", "b", "a"):
        log.record(
            tool=name, args={}, risk="read", decision="allow", approved=True, ok=True
        )
    assert len(log.list(tool="a")) == 2
    assert len(log.list(limit=1)) == 1
    assert log.list(since_ts=parse_since("1h"))


def test_parse_since() -> None:
    assert parse_since("2h", now=10_000) == 10_000 - 7200
    assert parse_since("1d", now=100_000) == 100_000 - 86_400
    with pytest.raises(ValueError):
        parse_since("tomorrow")


def test_agent_logs_allowed_denied_unknown_and_invalid(env) -> None:
    root, data, log = env
    (root / "a.txt").write_text("hi")
    registry = register_builtin_tools(
        ToolRegistry(), allowed_roots=[root], data_dir=data
    )
    llm = ScriptedLLM(
        [
            _call("read_file", path=str(root / "a.txt")),
            _call("nope"),
            _call("read_file"),
            _call("run_command", command="rm -rf /"),
            _call("write_file", path=str(root / "n.txt"), content="x"),
            _answer(),
        ]
    )
    result = asyncio.run(run_agent("go", llm=llm, registry=registry, action_log=log))
    assert result.ok
    rows = {r.decision: r for r in log.list(limit=20)}
    assert rows["allow"].ok is True
    assert "unknown_tool" in rows
    assert "invalid_args" in rows
    # blocked command and an unapproved write are both recorded as not run
    denied = [r for r in log.list(limit=20) if r.decision in ("deny", "ask")]
    assert {r.tool for r in denied} == {"run_command", "write_file"}
    assert all(not r.approved for r in denied)
    assert not (root / "n.txt").exists()


def test_agent_logs_failed_tool(env) -> None:
    root, data, log = env
    registry = register_builtin_tools(
        ToolRegistry(), allowed_roots=[root], data_dir=data
    )
    llm = ScriptedLLM([_call("read_file", path=str(root / "missing")), _answer()])
    asyncio.run(run_agent("go", llm=llm, registry=registry, action_log=log))
    rec = log.list()[0]
    assert rec.ok is False and rec.error


def test_write_creates_and_undo_removes(env) -> None:
    root, data, log = env
    result = _write(root, data, path=str(root / "new.txt"), content="hello")
    assert result.ok
    assert (root / "new.txt").read_text() == "hello"
    rid = _log_result(log, "write_file", result)
    undo_action(log, rid, [root])
    assert not (root / "new.txt").exists()
    assert log.get(rid).undone_at is not None


def test_write_edit_and_undo_restores_original(env) -> None:
    root, data, log = env
    target = root / "f.txt"
    target.write_text("original")
    result = _write(root, data, path=str(target), content="changed", overwrite=True)
    assert result.ok and target.read_text() == "changed"
    rid = _log_result(log, "write_file", result)
    undo_action(log, rid, [root])
    assert target.read_text() == "original"


def test_write_refuses_overwrite_without_flag(env) -> None:
    root, data, _ = env
    target = root / "f.txt"
    target.write_text("keep")
    result = _write(root, data, path=str(target), content="x")
    assert not result.ok and "overwrite" in (result.error or "")
    assert target.read_text() == "keep"


def test_write_rejects_outside_roots_and_sensitive(env, tmp_path: Path) -> None:
    root, data, _ = env
    assert not _write(root, data, path=str(tmp_path / "out.txt"), content="x").ok
    assert not _write(root, data, path=str(root / ".env"), content="K=1").ok
    assert not _write(root, data, path=str(root / "id_rsa"), content="x").ok
    assert not _write(
        root, data, path=str(root / ".ssh" / "authorized_keys"), content="x"
    ).ok


def test_write_refuses_symlink_and_data_dir(env, tmp_path: Path) -> None:
    root, data, _ = env
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    (root / "link").symlink_to(outside)
    assert not _write(
        root, data, path=str(root / "link"), content="x", overwrite=True
    ).ok
    assert outside.read_text() == "secret"
    # a root that contains the data dir must still not allow touching it
    wide = tmp_path
    res = asyncio.run(
        WriteFileTool([wide], data).run(
            WriteFileArgs(path=str(data / "actions.db"), content="x", overwrite=True)
        )
    )
    assert not res.ok and "data folder" in (res.error or "")


def test_write_size_cap_and_missing_parent(env) -> None:
    root, data, _ = env
    assert not _write(root, data, path=str(root / "big"), content="x" * 1_000_001).ok
    assert not _write(root, data, path=str(root / "no" / "f.txt"), content="x").ok


def test_move_and_undo(env) -> None:
    root, data, log = env
    (root / "a.txt").write_text("data")
    result = _move(root, data, src=str(root / "a.txt"), dst=str(root / "b.txt"))
    assert result.ok and not (root / "a.txt").exists()
    rid = _log_result(log, "move_file", result)
    undo_action(log, rid, [root])
    assert (root / "a.txt").read_text() == "data"
    assert not (root / "b.txt").exists()


def test_move_overwrite_backs_up_and_undo_restores_both(env) -> None:
    root, data, log = env
    (root / "a.txt").write_text("A")
    (root / "b.txt").write_text("B")
    assert not _move(root, data, src=str(root / "a.txt"), dst=str(root / "b.txt")).ok
    result = _move(
        root, data, src=str(root / "a.txt"), dst=str(root / "b.txt"), overwrite=True
    )
    assert result.ok and (root / "b.txt").read_text() == "A"
    rid = _log_result(log, "move_file", result)
    undo_action(log, rid, [root])
    assert (root / "a.txt").read_text() == "A"
    assert (root / "b.txt").read_text() == "B"


def test_move_obeys_roots_and_deny_list(env, tmp_path: Path) -> None:
    root, data, _ = env
    (root / "a.txt").write_text("A")
    (tmp_path / "x.txt").write_text("X")
    assert not _move(
        root, data, src=str(root / "a.txt"), dst=str(tmp_path / "o.txt")
    ).ok
    assert not _move(
        root, data, src=str(tmp_path / "x.txt"), dst=str(root / "x.txt")
    ).ok
    assert not _move(root, data, src=str(root / "a.txt"), dst=str(root / ".env")).ok
    (root / "id_ed25519").write_text("key")
    assert not _move(root, data, src=str(root / "id_ed25519"), dst=str(root / "k")).ok


def test_undo_refuses_when_file_changed(env) -> None:
    root, data, log = env
    target = root / "f.txt"
    result = _write(root, data, path=str(target), content="v1")
    rid = _log_result(log, "write_file", result)
    target.write_text("someone edited this")
    with pytest.raises(UndoError, match="changed"):
        undo_action(log, rid, [root])
    assert target.read_text() == "someone edited this"


def test_undo_twice_is_refused(env) -> None:
    root, data, log = env
    result = _write(root, data, path=str(root / "f.txt"), content="v1")
    rid = _log_result(log, "write_file", result)
    undo_action(log, rid, [root])
    with pytest.raises(UndoError, match="already undone"):
        undo_action(log, rid, [root])


def test_undo_move_refuses_if_source_exists(env) -> None:
    root, data, log = env
    (root / "a.txt").write_text("A")
    result = _move(root, data, src=str(root / "a.txt"), dst=str(root / "b.txt"))
    rid = _log_result(log, "move_file", result)
    (root / "a.txt").write_text("new file in the way")
    with pytest.raises(UndoError, match="already exists"):
        undo_action(log, rid, [root])
    assert (root / "b.txt").exists()


def test_undo_unknown_and_not_undoable(env) -> None:
    root, _, log = env
    with pytest.raises(UndoError, match="No action"):
        undo_action(log, 99, [root])
    rid = log.record(
        tool="read_file", args={}, risk="read", decision="allow", approved=True, ok=True
    )
    with pytest.raises(UndoError, match="cannot be undone"):
        undo_action(log, rid, [root])


def test_undo_respects_roots_and_tampered_backup(env, tmp_path: Path) -> None:
    root, data, log = env
    target = root / "f.txt"
    target.write_text("orig")
    result = _write(root, data, path=str(target), content="new", overwrite=True)
    rid = _log_result(log, "write_file", result)
    other = tmp_path / "elsewhere"
    other.mkdir()
    with pytest.raises(UndoError, match="outside allowed"):
        undo_action(log, rid, [other])
    backup = next(log.backup_dir.glob("*/original"))
    backup.write_text("evil")
    with pytest.raises(UndoError, match="backup"):
        undo_action(log, rid, [root])
    assert target.read_text() == "new"


def test_undo_rejects_bad_backup_token(env) -> None:
    root, data, log = env
    target = root / "f.txt"
    target.write_text("orig")
    undo = {
        "kind": "write",
        "path": str(target),
        "existed": True,
        "backup": "../../etc",
        "backup_sha": "x",
        "after_sha": __import__("hashlib").sha256(b"orig").hexdigest(),
    }
    rid = log.record(
        tool="write_file",
        args={},
        risk="write",
        decision="ask",
        approved=True,
        ok=True,
        undo=undo,
    )
    with pytest.raises(UndoError, match="invalid"):
        undo_action(log, rid, [root])
