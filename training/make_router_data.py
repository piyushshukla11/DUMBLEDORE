"""Training data for the spoken-task router: one request in, exactly one tool call out.

    python training/make_router_data.py --out data/router --count 1500 --seed 7

This is the job voice/brain.py gives a model for a task ("make a text file called
notes", "git status of my dumbledore project"): the same system prompt, the same tools
and the same JSON reply it is asked for at run time. Each example is a template filled
with words from the lists below, said the way speech to text writes it (no capitals,
"um", "can you", "please"). The home folder changes from example to example, so the model
learns to copy it from the prompt instead of remembering one.

The test requests in training/router_cases.py were written separately, with other
words and other names; check_no_overlap() makes sure none of them is in the data.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HOMES = [
    "/home/alex",
    "/home/priya",
    "/home/sam",
    "/home/maria",
    "/home/kenji",
    "/home/user",
    "/home/dev",
    "/Users/nora",
    "/home/li",
    "/home/omar",
]
FOLDERS = {
    "documents": "Documents",
    "downloads": "Downloads",
    "desktop": "Desktop",
    "pictures": "Pictures",
    "music": "Music",
    "videos": "Videos",
}
FILE_NAMES = [
    "notes",
    "todo",
    "shopping list",
    "ideas",
    "meeting notes",
    "packing list",
    "recipe",
    "budget",
    "poem",
    "grocery list",
    "workout plan",
    "reading list",
    "song lyrics",
    "project plan",
    "diary",
    "phone numbers",
    "gift ideas",
    "homework",
    "questions",
    "journal",
]
CONTENTS = [
    "milk eggs and bread",
    "call the bank on monday",
    "buy a new charger",
    "the wifi password is on the router",
    "finish the report by friday",
    "pack the blue jacket",
    "two cups of flour and one egg",
    "learn about neural networks",
    "pay the electricity bill",
    "water the plants",
    "the meeting is at ten",
    "book train tickets",
    "hello world",
    "practice guitar for twenty minutes",
    "ask about the internship",
]
FIND_WORDS = [
    "resume",
    "invoice",
    "passport scan",
    "tax return",
    "lecture slides",
    "wedding photos",
    "offer letter",
    "bank statement",
    "assignment",
    "screenshot",
    "certificate",
    "contract",
    "boarding pass",
    "syllabus",
]
PROJECTS = [
    "dumbledore",
    "website",
    "portfolio",
    "game",
    "chat app",
    "blog",
    "api",
    "notes app",
    "robot",
    "android app",
]
FACTS = [
    ("my favourite colour is green", "fact"),
    ("i prefer tea over coffee", "preference"),
    ("my sister's birthday is on june third", "fact"),
    ("i use dark mode everywhere", "preference"),
    ("my car is parked on level two", "fact"),
    ("i am allergic to peanuts", "fact"),
    ("we decided to use postgres for the project", "decision"),
    ("my gym days are monday and thursday", "fact"),
    ("i like short answers", "preference"),
    ("the team meeting moved to wednesdays", "decision"),
]
TOPICS = [
    "my sister",
    "my car",
    "my favourite colour",
    "coffee",
    "the project database",
    "my gym days",
    "allergies",
    "the team meeting",
]
TASKS = [
    "call mom",
    "take my medicine",
    "submit the assignment",
    "buy groceries",
    "check the oven",
    "join the standup",
    "stretch",
    "send the invoice",
    "drink water",
    "charge my phone",
]
WHENS = [
    "at five pm",
    "tomorrow morning",
    "in ten minutes",
    "tonight at nine",
    "on friday",
    "in an hour",
    "at 7 30",
    "next monday",
]
SITES = ["youtube", "github", "gmail", "reddit", "wikipedia", "maps", "calendar"]
SEARCH_SITES = ["youtube", "github", "google", "wikipedia", "maps", "stackoverflow"]
QUERIES = [
    "lofi music",
    "python tutorials",
    "how to cook pasta",
    "cat videos",
    "the weather in delhi",
    "best laptops 2026",
    "rust async",
    "football highlights",
    "piano covers",
    "black holes",
    "coffee shops near me",
    "linux commands",
]
APPS = [
    "terminal",
    "files",
    "spotify",
    "brave",
    "firefox",
    "calculator",
    "settings",
    "obsidian",
    "discord",
    "steam",
    "vlc",
    "code",
]
SCREEN_QUESTIONS = [
    "what error is showing",
    "which song is playing",
    "what is this window",
    "is there a red error",
    "what does the chart show",
]
NONSENSE = [
    "the purple of seventeen walking",
    "uh banana window quickly the",
    "fly the monday under",
    "seven blue fish theory",
    "and then the the because",
    "carpet ninety soft running",
    "if the yesterday orange",
    "the window ate my lamp sideways",
    "hmm the uh so",
    "cloud number spoon",
]
ASK_REPLIES = [
    "Sorry, what would you like me to do?",
    "I didn't catch that. What should I do?",
    "Could you say that again?",
]

LEADS = ["", "", "", "can you ", "could you ", "please ", "hey ", "um ", "okay ", "so "]
TAILS = ["", "", "", " please", " for me", " thanks"]


def file_part(name: str) -> str:
    return re.sub(r"\s+", "_", name.strip()) + ".txt"


def spoken(rng: random.Random, words: str) -> str:
    """How speech to text writes a request: sometimes polite, rarely capitalised."""
    text = rng.choice(LEADS) + words + rng.choice(TAILS)
    if rng.random() < 0.2:
        text = text[:1].upper() + text[1:]
    if rng.random() < 0.15:
        text += rng.choice([".", "?"])
    return text


def call(tool: str, **args: Any) -> dict[str, Any]:
    return {"tool": tool, "args": args}


# Each maker returns (request words, the one right reply).
def write_file(rng, home):
    name, content = rng.choice(FILE_NAMES), rng.choice(CONTENTS)
    key = rng.choice(list(FOLDERS))
    folder = f"{home}/{FOLDERS[key]}"
    form = rng.randrange(6)
    if form == 0:
        return f"make a text file called {name}", call(
            "write_file", path=f"{home}/Documents/{file_part(name)}", content=""
        )
    if form == 1:
        return f"create a file named {name} that says {content}", call(
            "write_file", path=f"{home}/Documents/{file_part(name)}", content=content
        )
    if form == 2:
        return f"write {content} in a new file called {name}", call(
            "write_file", path=f"{home}/Documents/{file_part(name)}", content=content
        )
    if form == 3:
        return f"make a file called {name} in my {key} with {content}", call(
            "write_file", path=f"{folder}/{file_part(name)}", content=content
        )
    if form == 4:
        return f"save a text file in {key} called {name}", call(
            "write_file", path=f"{folder}/{file_part(name)}", content=""
        )
    return f"new text file {name} saying {content}", call(
        "write_file", path=f"{home}/Documents/{file_part(name)}", content=content
    )


def read_file(rng, home):
    name = rng.choice(FILE_NAMES)
    key = rng.choice(list(FOLDERS))
    path = f"{home}/{FOLDERS[key]}/{file_part(name)}"
    words = rng.choice(
        [
            f"read {file_part(name)} in my {key}",
            f"what does the {name} file in {key} say",
            f"open and read {file_part(name)} from {key}",
            f"read me the file {file_part(name)} in {key}",
        ]
    )
    return words, call("read_file", path=path)


def list_dir(rng, home):
    key = rng.choice(list(FOLDERS))
    words = rng.choice(
        [
            f"what's in my {key} folder",
            f"show me my {key}",
            f"list the files in {key}",
            f"what files do i have in {key}",
            f"what is inside my {key} folder",
        ]
    )
    return words, call("list_dir", path=f"{home}/{FOLDERS[key]}")


def find_file(rng, home):
    name = rng.choice(FIND_WORDS)
    words = rng.choice(
        [
            f"find my {name}",
            f"where is my {name}",
            f"search my laptop for the {name}",
            f"look for my {name} file",
            f"where did i save the {name}",
            f"find the {name} pdf",
        ]
    )
    return words, call("find_file", name=name)


def move_file(rng, home):
    a, b = rng.sample(FILE_NAMES, 2)
    k1, k2 = rng.sample(list(FOLDERS), 2)
    if rng.random() < 0.5:
        folder = f"{home}/{FOLDERS[k1]}"
        return f"rename {file_part(a)} in {k1} to {file_part(b)}", call(
            "move_file", src=f"{folder}/{file_part(a)}", dst=f"{folder}/{file_part(b)}"
        )
    return f"move {file_part(a)} from {k1} to {k2}", call(
        "move_file",
        src=f"{home}/{FOLDERS[k1]}/{file_part(a)}",
        dst=f"{home}/{FOLDERS[k2]}/{file_part(a)}",
    )


def remember(rng, home):
    fact, kind = rng.choice(FACTS)
    lead = rng.choice(["remember that ", "don't forget that ", "keep in mind that "])
    return lead + fact, call("remember", text=fact, kind=kind)


def recall(rng, home):
    topic = rng.choice(TOPICS)
    words = rng.choice(
        [
            f"what did i tell you about {topic}",
            f"do you remember anything about {topic}",
            f"what do you know about {topic}",
            f"check your notes about {topic}",
        ]
    )
    return words, call("recall", query=topic.removeprefix("my ").removeprefix("the "))


def add_reminder(rng, home):
    task, when = rng.choice(TASKS), rng.choice(WHENS)
    form = rng.randrange(4)
    if form == 0:
        return f"remind me to {task} {when}", call("add_reminder", text=task, when=when)
    if form == 1:
        return f"remind me {when} to {task}", call("add_reminder", text=task, when=when)
    if form == 2:
        return f"set a reminder to {task} {when}", call(
            "add_reminder", text=task, when=when
        )
    return f"add a reminder to {task}", call("add_reminder", text=task, when=None)


def list_reminders(rng, home):
    words = rng.choice(
        [
            "what are my reminders",
            "show my reminders",
            "do i have any reminders",
            "what reminders do i have",
            "list my reminders",
            "what was i supposed to do",
        ]
    )
    return words, call("list_reminders")


def open_site(rng, home):
    form = rng.randrange(5)
    if form == 0:
        site = rng.choice(SITES)
        return rng.choice(
            [f"open {site}", f"go to {site}", f"take me to {site}"]
        ), call("open_site", site=site)
    site, q = rng.choice(SEARCH_SITES), rng.choice(QUERIES)
    if form == 1:
        return f"search {site} for {q}", call("open_site", site=site, search=q)
    if form == 2:
        return f"open {site} and search {q}", call("open_site", site=site, search=q)
    if form == 3:
        return f"play {q} on youtube", call("open_site", site="youtube", search=q)
    return rng.choice([f"google {q}", f"look up {q}", f"search the web for {q}"]), call(
        "open_site", site="google", search=q
    )


def open_app(rng, home):
    app = rng.choice(APPS)
    words = rng.choice(
        [
            f"open {app}",
            f"launch {app}",
            f"start the {app} app",
            f"open the {app} application",
            f"fire up {app}",
        ]
    )
    return words, call("open_app", name=app)


def git_status(rng, home):
    project = rng.choice(PROJECTS)
    words = rng.choice(
        [
            f"git status of my {project} project",
            f"what changed in my {project} repo",
            f"is the {project} repository clean",
            f"check git status for {project}",
        ]
    )
    return words, call("git_status", repo=project)


def git_log(rng, home):
    project = rng.choice(PROJECTS)
    n = rng.choice([3, 5, 10])
    words = rng.choice(
        [
            f"show the last {n} commits in {project}",
            f"what are the recent {n} commits of my {project} project",
            f"git log for {project}, last {n}",
        ]
    )
    return words, call("git_log", repo=project, limit=n)


def summarize(rng, home):
    name = rng.choice(FILE_NAMES)
    key = rng.choice(list(FOLDERS))
    words = rng.choice(
        [
            f"summarize {file_part(name)} in my {key}",
            f"give me a summary of the {name} file in {key}",
            f"sum up {file_part(name)} from {key}",
        ]
    )
    return words, call("summarize", path=f"{home}/{FOLDERS[key]}/{file_part(name)}")


def look_at_screen(rng, home):
    q = rng.choice(SCREEN_QUESTIONS)
    words = rng.choice([f"look at my screen and tell me {q}", f"check my screen, {q}"])
    return words, call("look_at_screen", question=q)


def ask(rng, home):
    return rng.choice(NONSENSE), {"ask": rng.choice(ASK_REPLIES)}


MAKERS = {
    write_file: 3,
    read_file: 1,
    list_dir: 2,
    find_file: 2,
    move_file: 1,
    remember: 2,
    recall: 1,
    add_reminder: 2,
    list_reminders: 1,
    open_site: 3,
    open_app: 2,
    git_status: 1,
    git_log: 1,
    summarize: 1,
    look_at_screen: 1,
    ask: 1,
}


def system_prompt(tools_json: str, home: str, short: bool = True) -> str:
    """The prompt voice/brain.py gives at run time, for another home folder."""
    from dumbledore.voice.brain import short_task_system, task_system

    class Tools:
        def schemas(self):
            return json.loads(tools_json)

    return (short_task_system if short else task_system)(Tools(), Path(home))


def real_tools_json() -> str:
    """The real task tools, as the running assistant offers them."""
    import tempfile

    from dumbledore.agent.fastpath import FastPath, FastPathLLM
    from dumbledore.assembly import build_registry
    from dumbledore.config import Settings
    from dumbledore.voice.brain import TASK_TOOLS

    settings = Settings(data_dir=Path(tempfile.mkdtemp()), screen_capture=True)
    registry, _ = build_registry(
        settings,
        FastPathLLM(FastPath("git_status", {})),
        restricted=True,
        allow_actions=True,
    )
    return json.dumps([t for t in registry.schemas() if t.get("name") in TASK_TOOLS])


def make(
    count: int, seed: int, tools_json: str, short: bool = True
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    makers = [m for m, w in MAKERS.items() for _ in range(w)]
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    tries = 0
    while len(out) < count and tries < count * 20:
        tries += 1
        home = rng.choice(HOMES)
        maker = rng.choice(makers)
        words, reply = maker(rng, home)
        said = spoken(rng, words)
        key = said.lower().strip(" .?")
        if key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "messages": [
                    {
                        "role": "system",
                        "content": system_prompt(tools_json, home, short),
                    },
                    {"role": "user", "content": said},
                    {"role": "assistant", "content": json.dumps(reply)},
                ],
                "kind": maker.__name__,
            }
        )
    return out


def check_no_overlap(examples: list[dict[str, Any]]) -> list[str]:
    """Test requests that also appear in the training data (should be none)."""
    sys.path.insert(0, str(Path(__file__).parent))
    from router_cases import CASES

    said = {e["messages"][1]["content"].lower().strip(" .?") for e in examples}
    return [c.said for c in CASES if c.said.lower().strip(" .?") in said]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--valid-share", type=float, default=0.05)
    parser.add_argument(
        "--full-prompt",
        action="store_true",
        help="Train on the full tool descriptions (router_prompt = full); slower.",
    )
    a = parser.parse_args()
    examples = make(a.count, a.seed, real_tools_json(), short=not a.full_prompt)
    clash = check_no_overlap(examples)
    if clash:
        sys.exit(f"test requests found in the training data: {clash}")
    cut = int(len(examples) * (1 - a.valid_share))
    a.out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", examples[:cut]), ("valid", examples[cut:])):
        with (a.out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for e in part:
                f.write(json.dumps({"messages": e["messages"]}) + "\n")
    print(
        json.dumps(
            {"examples": len(examples), "kinds": Counter(e["kind"] for e in examples)}
        )
    )


if __name__ == "__main__":
    main()
