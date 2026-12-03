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
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

MAX_REQUEST_CHARS = 140
# A path-like word: letters, digits and . _ / ~ -, no spaces, never starting with "-".
_PATH = r"[A-Za-z0-9_.~/][A-Za-z0-9_.~/\-]*"


@dataclass(frozen=True)
class FastPath:
    tool: str
    args: dict[str, Any]


def _norm(text: str) -> str:
    return " ".join(text.strip().rstrip("?!. ").split()).lower()


_RULES: list[tuple[re.Pattern[str], Any]] = []


def _rule(pattern: str):
    def register(fn):
        _RULES.append((re.compile(pattern, re.IGNORECASE), fn))
        return fn

    return register


@_rule(
    r"(?:git status|status|git st|what(?:'s| is| has)? (?:changed|modified)(?: in git)?"
    r"|(?:which|what) (?:git )?branch am i on|what branch is this"
    r"|is (?:my|the) (?:git )?(?:tree|repo|repository|working tree) clean)"
)
def _status(_m):
    return FastPath("git_status", {"repo": "."})


@_rule(r"(?:git diff|show (?:me )?(?:the )?diff|what(?:'s| is) (?:in )?the diff)")
def _diff(_m):
    return FastPath("git_diff", {"repo": ".", "staged": False})


@_rule(r"(?:git diff --staged|git diff --cached|(?:show )?(?:the )?staged diff)")
def _diff_staged(_m):
    return FastPath("git_diff", {"repo": ".", "staged": True})


@_rule(
    r"(?:git log|(?:show )?(?:the )?(?:recent |latest )?commits|"
    r"(?:show )?(?:the )?(?:git )?(?:log|history)|last (?P<n>\d{1,2}) commits)"
)
def _log(m):
    n = int(m.groupdict().get("n") or 10)
    return FastPath(
        "git_log", {"repo": ".", "limit": max(1, min(n, 50)), "oneline": True}
    )


@_rule(
    r"(?:ls|list (?:the )?(?:files|folder|directory)|"
    r"what(?:'s| is| files are| files is) (?:in|here)(?: this| the current)?(?: folder| directory)?|"
    r"what files are (?:here|in this (?:folder|directory)))"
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
    r"(?:list |show |what are )?(?:my )?reminders"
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


def match_fast_path(request: str) -> FastPath | None:
    """The one tool call that answers this request, or None to ask the model."""
    request = request.strip()
    if not request or len(request) > MAX_REQUEST_CHARS or "\n" in request:
        return None
    text = _norm(request)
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
