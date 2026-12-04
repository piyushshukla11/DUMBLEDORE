from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

import pytest

from dumbledore.tools.git import GitDiffArgs, GitDiffTool, GitStatusTool, _RepoArgs
from dumbledore.tools.paths import PathAccessError, validate_path


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    return tmp_path


def _status(repo: Path) -> str:
    return asyncio.run(GitStatusTool([repo]).run(_RepoArgs(repo=str(repo)))).output


def test_a_clean_tree_is_said_in_words(repo: Path) -> None:
    assert "Working tree clean" in _status(repo)


def test_a_changed_tree_is_not_called_clean(repo: Path) -> None:
    (repo / "a.txt").write_text("x")
    out = _status(repo)
    assert "a.txt" in out and "clean" not in out


def test_an_empty_diff_says_where_else_to_look(repo: Path) -> None:
    result = asyncio.run(GitDiffTool([repo]).run(GitDiffArgs(repo=str(repo))))
    assert "staged=true" in result.output


def test_a_refused_path_says_how_to_name_local_ones(tmp_path: Path) -> None:
    with pytest.raises(PathAccessError, match="relative path"):
        validate_path("/nowhere/else", [tmp_path])
