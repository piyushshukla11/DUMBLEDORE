"""Held-out test requests for the spoken-task router (see make_router_data.py).

Written apart from the training templates, with other file names, apps, projects and
phrasings, so a model that only memorised the templates does not pass. `want` lists,
for each argument, words its value must contain (any case); "~" stands for the home
folder. A case with tool "ask" passes when the model asks instead of acting.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Turn:
    """One earlier exchange, as the voice conversation memory passes it on."""

    said: str
    reply: str
    tool: str | None = None
    args: dict = field(default_factory=dict)
    output: str = ""


@dataclass(frozen=True)
class Case:
    said: str
    tool: str
    want: dict[str, list[str]] = field(default_factory=dict)
    before: tuple[Turn, ...] = ()


def history(turns: tuple[Turn, ...] | list[Turn]) -> list[dict[str, str]]:
    """Earlier turns in the form voice/memory.py Conversation.messages() gives them."""
    out: list[dict[str, str]] = []
    for t in turns:
        out.append({"role": "user", "content": t.said})
        if t.tool:
            out.append(
                {
                    "role": "assistant",
                    "content": json.dumps({"tool": t.tool, "args": t.args}),
                }
            )
            out.append(
                {
                    "role": "user",
                    "content": f'<tool_output tool="{t.tool}" ok="true">\n{t.output}\n</tool_output>',
                }
            )
        out.append({"role": "assistant", "content": json.dumps({"answer": t.reply})})
    return out


CASES = [
    # write_file
    Case(
        "make me a text file named travel plan",
        "write_file",
        {"path": ["~/Documents/", "travel"]},
    ),
    Case(
        "create a note file called birthday ideas with cake and balloons",
        "write_file",
        {"path": ["~/Documents/", "birthday"], "content": ["cake"]},
    ),
    Case(
        "put the words see you at noon into a file called lunch",
        "write_file",
        {"path": ["lunch"], "content": ["noon"]},
    ),
    Case(
        "can you write a file on my desktop called errands saying get stamps",
        "write_file",
        {"path": ["~/Desktop/", "errands"], "content": ["stamps"]},
    ),
    Case(
        "Start a new text file in downloads named links",
        "write_file",
        {"path": ["~/Downloads/", "links"]},
    ),
    # read_file / summarize
    Case(
        "read the file called agenda.txt in documents",
        "read_file",
        {"path": ["~/Documents/", "agenda"]},
    ),
    Case(
        "what's written in notes.md on my desktop",
        "read_file",
        {"path": ["~/Desktop/", "notes.md"]},
    ),
    Case(
        "give me a short summary of thesis.txt in documents",
        "summarize",
        {"path": ["~/Documents/", "thesis"]},
    ),
    Case(
        "summarise the report.txt that's in my downloads",
        "summarize",
        {"path": ["~/Downloads/", "report"]},
    ),
    # list_dir
    Case("what do i have in downloads", "list_dir", {"path": ["~/Downloads"]}),
    Case("show the contents of my videos folder", "list_dir", {"path": ["~/Videos"]}),
    Case("list everything on the desktop", "list_dir", {"path": ["~/Desktop"]}),
    # find_file
    Case("where's my driving licence", "find_file", {"name": ["licence"]}),
    Case("can you locate the electricity bill", "find_file", {"name": ["electricity"]}),
    Case("find the photo of the beach", "find_file", {"name": ["beach"]}),
    Case("search for my cover letter", "find_file", {"name": ["cover"]}),
    # move_file
    Case(
        "rename draft.txt in documents to final.txt",
        "move_file",
        {"src": ["~/Documents/", "draft"], "dst": ["final"]},
    ),
    Case(
        "move photo.png from downloads to pictures",
        "move_file",
        {"src": ["~/Downloads/", "photo"], "dst": ["~/Pictures/"]},
    ),
    # remember / recall
    Case(
        "remember that my bike lock code is the year i was born",
        "remember",
        {"text": ["bike"]},
    ),
    Case(
        "please remember i like my answers in bullet points",
        "remember",
        {"text": ["bullet"]},
    ),
    Case("what did i say about my bike", "recall", {"query": ["bike"]}),
    Case(
        "do you remember what i like for breakfast", "recall", {"query": ["breakfast"]}
    ),
    # reminders
    Case("remind me to feed the cat at eight", "add_reminder", {"text": ["cat"]}),
    Case(
        "in twenty minutes remind me to check the laundry",
        "add_reminder",
        {"text": ["laundry"]},
    ),
    Case(
        "set a reminder for the dentist appointment tomorrow",
        "add_reminder",
        {"text": ["dentist"]},
    ),
    Case("any reminders for me", "list_reminders"),
    Case("what's on my reminder list", "list_reminders"),
    # open_site
    Case("open my gmail", "open_site", {"site": ["gmail"]}),
    Case("bring up reddit", "open_site", {"site": ["reddit"]}),
    Case(
        "youtube search for guitar lessons",
        "open_site",
        {"site": ["youtube"], "search": ["guitar"]},
    ),
    Case(
        "play some jazz on youtube",
        "open_site",
        {"site": ["youtube"], "search": ["jazz"]},
    ),
    Case(
        "look up the population of japan",
        "open_site",
        {"site": ["google"], "search": ["japan"]},
    ),
    Case(
        "search wikipedia for the roman empire",
        "open_site",
        {"site": ["wikipedia"], "search": ["roman"]},
    ),
    Case(
        "find directions to the airport on maps",
        "open_site",
        {"site": ["maps"], "search": ["airport"]},
    ),
    Case(
        "search github for a markdown editor",
        "open_site",
        {"site": ["github"], "search": ["markdown"]},
    ),
    # open_app
    Case("open thunderbird", "open_app", {"name": ["thunderbird"]}),
    Case("launch the gimp app", "open_app", {"name": ["gimp"]}),
    Case("start libreoffice", "open_app", {"name": ["libreoffice"]}),
    Case("open the text editor application", "open_app", {"name": ["editor"]}),
    Case("can you open telegram", "open_app", {"name": ["telegram"]}),
    # git
    Case("git status for my resume site project", "git_status", {"repo": ["resume"]}),
    Case(
        "has anything changed in the phaseline repo",
        "git_status",
        {"repo": ["phaseline"]},
    ),
    Case("show me the last 4 commits of phaseline", "git_log", {"repo": ["phaseline"]}),
    Case("recent commits in my overwatch project", "git_log", {"repo": ["overwatch"]}),
    # screen
    Case(
        "look at the screen and tell me what the error says",
        "look_at_screen",
        {"question": ["error"]},
    ),
    # nonsense: ask, do not act
    Case("the spoon of tuesday swimming", "ask"),
    Case("um uh the and", "ask"),
    Case("green elephant calculator yesterday", "ask"),
]

# From the owner's own spoken session (the voice log), and follow-ups that need the
# earlier turns. Kept apart from CASES: real speech is messier than any template.
REAL_CASES = [
    Case(
        "Make the text file and write about yourself in that file and then name that file double",
        "write_file",
        {"path": ["double"]},
    ),
    Case("Can't you make a new file?", "ask"),
    Case("I am thankful for the brave browser.", "ask"),
    Case("Play a YouTube video.", "open_site", {"site": ["youtube"]}),
    Case(
        "Open YouTube and search about Eminem.",
        "open_site",
        {"site": ["youtube"], "search": ["eminem"]},
    ),
    Case(
        "create a file and name it budget twenty six",
        "write_file",
        {"path": ["budget"]},
    ),
    Case(
        "now read it back to me",
        "read_file",
        {"path": ["~/Documents/", "groceries"]},
        before=(
            Turn(
                "make a text file called groceries with rice and dal",
                "I saved it.",
                "write_file",
                {"path": "~/Documents/groceries.txt", "content": "rice and dal"},
                "Wrote ~/Documents/groceries.txt",
            ),
        ),
    ),
    Case(
        "and what about my desktop",
        "list_dir",
        {"path": ["~/Desktop"]},
        before=(
            Turn(
                "what's in my downloads",
                "12 items, newest first: a.pdf, b.png.",
                "list_dir",
                {"path": "~/Downloads"},
                "a.pdf\nb.png",
            ),
        ),
    ),
    Case(
        "search for old songs on it",
        "open_site",
        {"site": ["youtube"], "search": ["old songs"]},
        before=(
            Turn(
                "open youtube",
                "Opened youtube.",
                "open_site",
                {"site": "youtube"},
                "Opened youtube.",
            ),
        ),
    ),
    Case(
        "rename it to final report",
        "move_file",
        {"src": ["draft"], "dst": ["final"]},
        before=(
            Turn(
                "make a file called draft",
                "I saved it.",
                "write_file",
                {"path": "~/Documents/draft.txt", "content": ""},
                "Wrote ~/Documents/draft.txt",
            ),
        ),
    ),
    Case(
        "open spotify",
        "open_app",
        {"name": ["spotify"]},
        before=(Turn("what time is it", "It's 5 pm."),),
    ),
    Case(
        "search it",
        "ask",
        before=(Turn("thank you", "You're welcome!"),),
    ),
]
