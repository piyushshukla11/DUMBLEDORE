from __future__ import annotations

from pathlib import Path

import pytest

from dumbledore.agent.fastpath import match_fast_path, plain_words
from dumbledore.agent.overview import overview_steps


# Written as speech-to-text wrote them for synthetic speech.
@pytest.mark.parametrize(
    ("heard", "tool"),
    [
        ("Get status", "git_status"),
        ("Can you open the browser please?", "open_app"),
        ("Um, what files are in this folder?", "list_dir"),
        ("Okay, open YouTube.", "open_site"),
        ("Hey, show me my reminders", "list_reminders"),
        ("Please show me the recent commits.", "git_log"),
        ("Open GitHub, please.", "open_site"),
        ("Launch files for me.", "open_app"),
        ("Hey Jarvis, could you open the browser", "open_app"),
    ],
)
def test_politeness_and_hesitation_do_not_matter(heard: str, tool: str) -> None:
    found = match_fast_path(heard, apps={"browser", "files"})
    assert found is not None and found.tool == tool


def test_words_to_search_for_are_left_as_said() -> None:
    found = match_fast_path("search youtube for wait for me")
    assert found is not None and found.args["search"] == "wait for me"


@pytest.mark.parametrize(
    "heard",
    [
        "can you delete everything please",
        "okay open the browser and run the script",
        "please",
        "hey",
    ],
)
def test_other_requests_still_go_to_the_model(heard: str) -> None:
    assert match_fast_path(heard, apps={"browser"}) is None


def test_ordinary_words_are_not_eaten() -> None:
    assert plain_words("solve this") == "solve this"
    assert plain_words("history of the project") == "history of the project"


def test_a_politely_asked_overview(tmp_path: Path) -> None:
    assert overview_steps("Could you tell me what this project does?", tmp_path)


@pytest.mark.parametrize(
    "said",
    [
        "list the files in this folder",
        "list files in the current folder",
        "show me the files here",
        "show files in this directory",
        "okay, can you list the files in my folder please",
    ],
)
def test_this_folder_is_not_a_folder_called_this(said: str) -> None:
    found = match_fast_path(said)
    assert found is not None and found.args == {"path": "."}


def test_a_named_folder_is_still_listed() -> None:
    found = match_fast_path("list the files in the docs folder")
    assert found is not None and found.args == {"path": "docs"}
