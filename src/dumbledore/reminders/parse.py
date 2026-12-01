from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, time, timedelta

import dateparser

DEFAULT_HOUR = 9
MAX_WHEN_CHARS = 80
MAX_SENTENCE_CHARS = 1000

_EXPLICIT_TIME_RE = re.compile(
    r"\b(\d{1,2}(:\d{2})?\s*(am|pm)|\d{1,2}:\d{2}|noon|midnight|morning|afternoon|"
    r"evening|tonight|night|in\s+\d+\s+(second|minute|hour|min|hr)s?|an?\s+hour)\b",
    re.IGNORECASE,
)

# Phrases that usually start the "when" part of a sentence.
_WHEN_START_RE = re.compile(
    r"\b(?:tomorrow|today|tonight|next|this|by|on|before|after|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"
    r"|\b(?:in|at)\s+\d",
    re.IGNORECASE,
)

_TRIGGERS = (
    r"remind\s+me\s+to",
    r"remind\s+me",
    r"don'?t\s+forget\s+to",
    r"i\s+need\s+to",
    r"i\s+have\s+to",
    r"i\s+must",
    r"i\s+should",
    r"i\s+promised\s+to",
    r"i\s+will",
    r"i'll",
    r"to-?do\s*:",
)
_TRIGGER_RE = re.compile(
    r"(?:^|[.;,]\s*|\band\s+)(?P<trigger>"
    + "|".join(_TRIGGERS)
    + r")(?!\w)\s*(?P<rest>.+)$",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(r"^(not|never|n't)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Candidate:
    task: str
    due: datetime | None
    trigger: str


def parse_when(text: str, now: datetime | None = None) -> datetime | None:
    """Turn a phrase such as 'tomorrow at 5pm' into a future local datetime."""
    now = now or datetime.now().astimezone()
    cleaned = text.strip().strip(".,")
    # No real date phrase is this long, and the parser slows down badly on long input.
    if len(cleaned) > MAX_WHEN_CHARS or not any(ch.isalpha() for ch in cleaned):
        return None  # a bare number is too ambiguous to trust
    settings = {
        "PREFER_DATES_FROM": "future",
        "RETURN_AS_TIMEZONE_AWARE": True,
        "RELATIVE_BASE": now.replace(tzinfo=None),
    }
    parsed = dateparser.parse(cleaned, settings=settings)
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=now.tzinfo)
    # "friday" alone means a day, not midnight: pick a sensible hour.
    if parsed.time() == time(0, 0) and not _EXPLICIT_TIME_RE.search(cleaned):
        parsed = parsed.replace(hour=DEFAULT_HOUR)
    if parsed <= now:
        # "by 9am" said at 10am most likely means tomorrow.
        if now - parsed < timedelta(days=1) and _EXPLICIT_TIME_RE.search(cleaned):
            parsed += timedelta(days=1)
        else:
            return None
    return parsed


def _split_task_and_when(rest: str, now: datetime) -> tuple[str, datetime | None]:
    rest = rest.strip().rstrip(".!")
    for match in _WHEN_START_RE.finditer(rest):
        due = parse_when(rest[match.start() :], now)
        if due is not None:
            task = rest[: match.start()].strip(" ,.-")
            if task:
                return task, due
    return rest.strip(" ,.-"), None


def extract_commitment(text: str, now: datetime | None = None) -> Candidate | None:
    """Find a commitment in a sentence, using fixed patterns only."""
    now = now or datetime.now().astimezone()
    text = text.strip()[:MAX_SENTENCE_CHARS]
    match = _TRIGGER_RE.search(text)
    if match is None:
        return None
    trigger = re.sub(r"\s+", " ", match.group("trigger").lower())
    rest = match.group("rest").strip()
    if _NEGATION_RE.match(rest):
        return None

    if trigger == "remind me":
        # "remind me tomorrow at 5pm to call mom"
        lead = re.match(r"(?P<when>.+?)\s+to\s+(?P<task>.+)$", rest, re.IGNORECASE)
        if lead:
            due = parse_when(lead.group("when"), now)
            if due is not None:
                return Candidate(lead.group("task").strip(" ,."), due, trigger)
        return None

    task, due = _split_task_and_when(rest, now)
    if len(task) < 3:
        return None
    return Candidate(task, due, trigger)
