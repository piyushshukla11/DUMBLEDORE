from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path

import pytest

from dumbledore.agent.fastpath import FastPath, find_project, match_fast_path
from dumbledore.tools.find import FindFileArgs, FindFileTool
from dumbledore.voice.speakable import speakable


@pytest.mark.parametrize(
    ("said", "site", "search"),
    [
        ("Open YouTube and search about Eminem.", "youtube", "eminem"),
        ("open youtube, and then play lofi beats", "youtube", "lofi beats"),
        ("play a youtube video about chess", "youtube", "chess"),
        ("play some music by arijit singh", "youtube", "arijit singh"),
        ("search about cats on youtube", "youtube", "cats"),
        ("search for cheap flights to goa", "google", "cheap flights to goa"),
        ("google eminem", "google", "eminem"),
        ("look up the eiffel tower", "google", "the eiffel tower"),
        ("what's the weather in delhi", "google", "weather in delhi"),
        ("search google for python tutorials", "google", "python tutorials"),
    ],
)
def test_searches_open_the_right_page(said: str, site: str, search: str) -> None:
    assert match_fast_path(said) == FastPath(
        "open_site", {"site": site, "search": search}
    )


@pytest.mark.parametrize(
    "said",
    [
        "search for my resume",  # the user's own things are not looked up on the web
        "look up that file",
        "search for it",
        "just search it",  # needs the conversation: left to the model
        "google maps",
    ],
)
def test_own_things_are_never_searched_on_the_web(said: str) -> None:
    found = match_fast_path(said)
    assert (
        found is None or found.tool != "open_site" or found.args.get("site") != "google"
    )


@pytest.mark.parametrize(
    ("said", "path"),
    [
        ("what's in my downloads folder", "~/Downloads"),
        ("show me my documents", "~/Documents"),
        ("list the files in my pictures folder", "~/Pictures"),
        ("what is in my home folder", "~"),
    ],
)
def test_the_usual_folders(said: str, path: str) -> None:
    assert match_fast_path(said) == FastPath("list_dir", {"path": path})


@pytest.mark.parametrize(
    ("said", "name"),
    [
        ("find my resume", "resume"),
        ("where is my passport scan", "passport scan"),
        ("locate the budget spreadsheet", "budget spreadsheet"),
        ("find my tax return pdf", "tax return"),
    ],
)
def test_finding_a_file_by_name(said: str, name: str) -> None:
    assert match_fast_path(said) == FastPath("find_file", {"name": name})


@pytest.mark.parametrize(
    "said",
    [
        "where is the file you just made",
        "find it",
        "where is that",
        "find the last one",
    ],
)
def test_references_to_the_conversation_go_to_the_model(said: str) -> None:
    found = match_fast_path(said)
    assert found is None or found.tool != "find_file"


def test_a_project_is_found_by_its_name(tmp_path: Path) -> None:
    project = tmp_path / "Projects" / "Personal Projects" / "my-cool_app"
    project.mkdir(parents=True)
    (project / "README.md").write_text("# hi")
    (tmp_path / ".hidden" / "mycoolapp").mkdir(parents=True)
    assert find_project("my cool app", tmp_path) == project
    assert find_project("nothing like it", tmp_path) is None


def tree(tmp_path: Path) -> Path:
    for name in [
        "Work/Resume.pdf",
        "Work/old/resume_2024.docx",
        "Downloads/my-resume (1).pdf",
        ".cache/resume.tmp",
        "node_modules/resume/index.js",
        ".ssh/resume_key",
        "notes.txt",
    ]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    now = time.time()
    os.utime(tmp_path / "Downloads/my-resume (1).pdf", (now, now))
    os.utime(tmp_path / "Work/Resume.pdf", (now - 100, now - 100))
    os.utime(tmp_path / "Work/old/resume_2024.docx", (now - 1000, now - 1000))
    return tmp_path


def test_find_file_finds_by_name_newest_first(tmp_path: Path) -> None:
    root = tree(tmp_path)
    result = asyncio.run(
        FindFileTool([root]).run(FindFileArgs(name="resume", folder=str(root)))
    )
    assert result.ok
    lines = result.output.splitlines()
    assert lines[0].startswith("Found 3 matching 'resume'")
    assert lines[1].endswith("my-resume (1).pdf") and lines[2].endswith("Resume.pdf")
    # hidden folders, program folders and secret files are not searched or shown
    assert ".cache" not in result.output and "node_modules" not in result.output
    assert ".ssh" not in result.output


def test_find_file_stays_inside_allowed_folders(tmp_path: Path) -> None:
    result = asyncio.run(
        FindFileTool([tmp_path / "Work"]).run(FindFileArgs(name="resume", folder="/"))
    )
    assert not result.ok


def test_nothing_found_is_said_plainly(tmp_path: Path) -> None:
    root = tree(tmp_path)
    result = asyncio.run(
        FindFileTool([root]).run(FindFileArgs(name="passport", folder=str(root)))
    )
    assert result.ok and result.output.startswith("No file named like 'passport'")


def test_a_folder_is_said_newest_first_and_short(tmp_path: Path) -> None:
    for n, name in enumerate(["a.txt", "b.txt", "c" * 60 + ".txt"]):
        (tmp_path / name).write_text("x")
        os.utime(tmp_path / name, (1000 + n, 1000 + n))
    said = speakable(
        "list_dir", "a.txt\nb.txt\n" + "c" * 60 + ".txt", {"path": str(tmp_path)}
    )
    assert said.startswith("3 items, newest first: ccccc")
    assert "..." in said and said.endswith("b.txt and a.txt.")
    assert speakable("list_dir", "") == "That folder is empty."


def test_found_files_are_said_briefly() -> None:
    out = "Found 2 matching 'resume', newest first:\n/home/u/Work/Resume.pdf\n/home/u/old/cv.pdf"
    assert speakable("find_file", out) == (
        "Found 2. The newest is Resume.pdf, in /home/u/Work. Others: cv.pdf."
    )
    assert speakable("open_site", "Opened https://x") == "Opened https://x"
