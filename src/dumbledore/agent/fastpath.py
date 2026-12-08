"""Plain requests that need no model: "git status", "ls", "read notes.txt", "remind me ...".

A model that has to think about "what files are in this folder" is slow and sometimes
wrong; the answer is one tool call. These patterns are deliberately narrow: the whole request
must match, so anything with extra words ("read README and summarize it") still goes to the
model. A match does not skip any rule: the step is played through the normal agent loop, so
the same permission check, approval question, path validation and action log apply as if a
model had asked for the tool.
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

from dumbledore.tools.web import DEFAULT_SITES, SEARCH_URLS

MAX_REQUEST_CHARS = 140
# A path-like word: letters, digits and . _ / ~ -, no spaces, never starting with "-".
_PATH = r"[A-Za-z0-9_.~/][A-Za-z0-9_.~/\-]*"


@dataclass(frozen=True)
class FastPath:
    tool: str
    args: dict[str, Any]
    # The request itself asked for exactly this ("what's on my screen"), so it needs no
    # second question. Only ever set by the rules below, never by a model.
    asked_for: bool = False


# The words people put around a spoken request: "okay, can you open the browser, please".
_LEAD = re.compile(
    r"^(?:(?:um+|uh+|uhm|erm|hmm+|hey|hi|okay|ok|so|now|jarvis|dumbledore|please"
    r"|(?:can|could|would|will) you)\b[,.!]?\s*)+",
    re.IGNORECASE,
)
# After a comma "please" is never part of the request.
_TRAIL_COMMA = re.compile(r",\s*(?:please|thanks|thank you)$", re.IGNORECASE)
_TRAIL = re.compile(r"\s+(?:please|for me)$", re.IGNORECASE)
# These end in free words ("search for ..."), which are left exactly as said.
_FREE_TEXT = re.compile(r"^(?:search|find|look up|play|remind)\b", re.IGNORECASE)


def plain_words(request: str) -> str:
    """The request without politeness and hesitation around it."""
    text = _LEAD.sub("", request.strip()).rstrip("?!. ")
    text = _TRAIL_COMMA.sub("", text)
    if not _FREE_TEXT.match(text):
        text = _TRAIL.sub("", text)
    return text


def _norm(text: str) -> str:
    return " ".join(text.strip().rstrip("?!. ").split()).lower()


_RULES: list[tuple[re.Pattern[str], Any]] = []


def _rule(pattern: str):
    def register(fn):
        _RULES.append((re.compile(pattern, re.IGNORECASE), fn))
        return fn

    return register


@_rule(
    r"(?:git status|get status|status|git st|what(?:'s| is| has)? (?:changed|modified)(?: in git)?"
    r"|(?:which|what) (?:git )?branch am i on|what branch is this"
    r"|is (?:my|the) (?:git )?(?:tree|repo|repository|working tree) clean)"
)
def _status(_m):
    return FastPath("git_status", {"repo": "."})


@_rule(
    r"(?:git diff|get diff|show (?:me )?(?:the )?diff|what(?:'s| is) (?:in )?the diff)"
)
def _diff(_m):
    return FastPath("git_diff", {"repo": ".", "staged": False})


@_rule(
    r"(?:what(?:'s| is| do you see) on (?:my|the|this) screen"
    r"|(?:look at|describe|read|check) (?:my|the|this) screen"
    r"|what am i looking at|(?:can you )?see (?:my|the) screen|what do you see"
    r"|what(?:'s| is) on screen)"
)
def _screen(_m):
    return FastPath("look_at_screen", {}, asked_for=True)


@_rule(r"(?:git diff --staged|git diff --cached|(?:show )?(?:the )?staged diff)")
def _diff_staged(_m):
    return FastPath("git_diff", {"repo": ".", "staged": True})


@_rule(
    r"(?:git log|get log|(?:show (?:me )?)?(?:the |my )?(?:recent |latest )?commits|"
    r"(?:show (?:me )?)?(?:the )?(?:git )?(?:log|history)|last (?P<n>\d{1,2}) commits)"
)
def _log(m):
    n = int(m.groupdict().get("n") or 10)
    return FastPath(
        "git_log", {"repo": ".", "limit": max(1, min(n, 50)), "oneline": True}
    )


@_rule(
    r"(?:ls|list (?:the )?(?:files|folder|directory)|"
    r"what(?:'s| is| files are| files is) (?:in|here)(?: this| the current)?(?: folder| directory)?|"
    r"what files are (?:here|in this (?:folder|directory))|"
    # Without this, "this folder" reads as a folder called "this".
    r"(?:ls|list|show(?: me)?) (?:the )?(?:files|contents) "
    r"(?:here|in here|(?:in|of) (?:this|my|the current|current) (?:folder|directory)))"
)
def _ls_here(_m):
    return FastPath("list_dir", {"path": "."})


@_rule(
    rf"(?:ls|list (?:the )?(?:files|contents) (?:in|of)|what(?:'s| is| files are) in)"
    rf" (?:the )?(?P<p>{_PATH})(?: folder| directory)?"
)
def _ls_path(m):
    return FastPath("list_dir", {"path": m.group("p")})


@_rule(
    r"(?:list |show (?:me )?|what are )?(?:my )?reminders"
    r"|what(?:'s| is) on my reminders"
)
def _reminders(_m):
    return FastPath("list_reminders", {})


@_rule(rf"(?:read|cat|show|open)(?: me)?(?: the)?(?: file)? (?P<p>{_PATH})")
def _read(m):
    path = m.group("p")
    # Needs to look like a file: an extension or a folder part. "read README" is left to the
    # model, which can look for the right file.
    if "." not in path and "/" not in path:
        return None
    # "open github.com" is a website, not a file: leave it to the model (and the trust rules).
    if "/" not in path and path.lower().endswith(
        (".com", ".org", ".net", ".io", ".dev")
    ):
        return None
    return FastPath("read_file", {"path": path})


def _reminder(request: str) -> FastPath | None:
    # Only when a clear future time is in the sentence; the model handles the vague ones.
    from dumbledore.reminders.parse import extract_commitment

    found = extract_commitment(request)
    if found is None or found.due is None:
        return None
    return FastPath(
        "add_reminder",
        {"text": found.task, "when": found.due.strftime("%B %d %Y %I:%M %p")},
    )


def _site_request(text: str, names: Collection[str]) -> FastPath | None:
    """ "open youtube", "search youtube for lofi", "play lofi on youtube". Only for site names
    the user has set up; a link or an unknown name is left to the model (and will ask)."""
    if not names:
        return None
    site = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    opened = re.fullmatch(
        rf"(?:open|launch|go to|take me to|show me)(?: the)? (?P<s>{site})(?: website| site| page)?",
        text,
    )
    if opened:
        return FastPath("open_site", {"site": opened.group("s")})
    for pattern in (
        rf"(?:search|look up|find)(?: for)? (?P<q>.{{1,100}}?) (?:on|in) (?P<s>{site})",
        rf"search (?P<s>{site}) for (?P<q>.{{1,100}})",
        r"play (?P<q>.{1,100}?) on (?P<s>youtube)",
    ):
        found = re.fullmatch(pattern, text)
        if found and found.group("s") in SEARCH_URLS:
            return FastPath(
                "open_site", {"site": found.group("s"), "search": found.group("q")}
            )
    return None


def _app_request(text: str, apps: Collection[str]) -> FastPath | None:
    """ "open spotify", "launch the terminal". Only names of installed programs."""
    found = re.fullmatch(
        r"(?:open|launch|start)(?: up)?(?: the| my)? (?P<a>.{1,60}?)(?: app)?", text
    )
    if found and found.group("a") in apps:
        return FastPath("open_app", {"name": found.group("a")})
    return None


def match_fast_path(
    request: str,
    sites: Collection[str] | None = None,
    apps: Collection[str] | None = None,
) -> FastPath | None:
    """The one tool call that answers this request, or None to ask the model.

    `sites` are the website names the user can open by voice (default: the built-in ones),
    `apps` the names of installed programs (default: none)."""
    request = request.strip()
    if not request or len(request) > MAX_REQUEST_CHARS or "\n" in request:
        return None
    request = plain_words(request)
    text = _norm(request)
    found_site = _site_request(text, set(DEFAULT_SITES) if sites is None else sites)
    if found_site is not None:
        return found_site
    found_app = _app_request(text, apps or ())
    if found_app is not None:
        return found_app
    # Staged diff must be tried before the general diff.
    ordered = sorted(_RULES, key=lambda rule: rule[1] is not _diff_staged)
    for pattern, build in ordered:
        match = pattern.fullmatch(text)
        if match:
            found = build(match)
            if found is not None:
                return found
    if re.match(r"remind me\b", text):
        return _reminder(request)
    return None


_FRAME = re.compile(
    r'<tool_output tool="[^"]*" ok="(true|false)">\n(.*?)\n</tool_output>', re.DOTALL
)


class FastPathLLM:
    """Plays the one tool call, then gives the tool's own output as the answer.

    It has the same two methods a real model client has, so the agent loop (and with it the
    permission rules, approvals and the action log) runs exactly as it does for a model.
    """

    def __init__(self, path: FastPath) -> None:
        self._path = path
        self._turn = 0

    def asked_for(self, tool: str, args: dict[str, Any]) -> bool:
        """Was this exact call what the request asked for in so many words?"""
        if not self._path.asked_for or tool != self._path.tool:
            return False
        # The defaults the tool filled in are fine; anything else was not asked for.
        return all(args.get(k) == v for k, v in self._path.args.items())

    async def chat(
        self,
        messages: Sequence[Any],
        *,
        response_schema: Any = None,
        schema_name: str | None = None,
    ) -> str:
        self._turn += 1
        if self._turn == 1:
            return json.dumps({"tool": self._path.tool, "args": self._path.args})
        last = messages[-1]
        content = getattr(last, "content", None) or last.get("content", "")
        found = _FRAME.search(content)
        if found is None:
            return json.dumps({"answer": "Nothing was done."})
        ok, body = found.group(1) == "true", found.group(2).strip()
        return json.dumps({"answer": body if ok else f"That did not work: {body}"})
