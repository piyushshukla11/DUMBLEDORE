from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from dumbledore.tools.code import ApplyPatchArgs, ApplyPatchTool
from dumbledore.tools.files import WriteFileArgs, WriteFileTool
from dumbledore.tools.syntax import parse_problem


@pytest.mark.parametrize(
    ("name", "good", "bad"),
    [
        ("a.py", "x = 1\n", "def f(:\n"),
        ("a.json", '{"a": 1}', '{"a": 1,}'),
        ("a.toml", "a = 1\n", "a = \n"),
    ],
)
def test_known_types_are_parsed(name: str, good: str, bad: str) -> None:
    assert parse_problem(Path(name), good) is None
    assert parse_problem(Path(name), bad)


def test_other_files_are_not_judged() -> None:
    assert parse_problem(Path("a.md"), "{{{") is None


def test_the_file_is_parsed_and_not_run(tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    assert parse_problem(Path("a.py"), f"open({str(marker)!r}, 'w')\n") is None
    assert not marker.exists()


def _patch(root: Path, content: str, old: str, new: str) -> str:
    (root / "m.py").write_text(content)
    tool = ApplyPatchTool([root], root.parent / "data")
    args = ApplyPatchArgs(path=str(root / "m.py"), edits=[{"old": old, "new": new}])
    result = asyncio.run(tool.run(args))
    assert result.ok
    return result.output


def test_a_patch_that_breaks_a_file_says_so(tmp_path: Path) -> None:
    root = tmp_path / "p"
    root.mkdir()
    out = _patch(root, "def f():\n    return 1\n", "return 1", "return (1")
    assert "does not parse" in out and "line 2" in out


def test_good_patches_and_old_damage_stay_quiet(tmp_path: Path) -> None:
    root = tmp_path / "p"
    root.mkdir()
    assert "Warning" not in _patch(root, "a = 1\n", "1", "2")
    assert "Warning" not in _patch(root, "a = (\nb = 1\n", "1", "2")


def test_a_broken_new_file_is_reported(tmp_path: Path) -> None:
    root = tmp_path / "p"
    root.mkdir()
    tool = WriteFileTool([root], tmp_path / "data")
    result = asyncio.run(
        tool.run(WriteFileArgs(path=str(root / "c.json"), content="{"))
    )
    assert result.ok and "does not parse" in result.output
