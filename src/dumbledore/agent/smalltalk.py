"""Answers that need no big model: the clock, and chit-chat for a small one.

A very small model (about 0.5 billion parameters) is quick but cannot be trusted with facts
or tools: measured here it made up the time and picked the wrong tool for several plain
requests, and as a judge of what is small talk it let 13 of 30 real requests through. So it
is only ever given sentences that match a strict list of greetings and thanks, word for
word, and it gets no tools. Anything else, or any doubt, goes to the main model.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from dumbledore.llm_errors import LLMError

NAMES = ("dumbledore", "jarvis")
MAX_WORDS = 8

_SMALL_TALK = re.compile(
    r"(?:"
    r"(?:hello|hi|hey|hiya|yo|howdy)(?: there)?"
    r"|good (?:morning|afternoon|evening|night)"
    r"|(?:thanks|thank you|cheers)(?: (?:so|very) much| a lot)?"
    r"|how are you(?: doing)?(?: today| now)?"
    r"|who are you|what(?:'s| is) your name|what are you"
    r"|(?:tell me|say) (?:a|another) (?:short |quick |funny )?joke|make me laugh"
    r"|(?:nice|good|great|glad) to (?:meet|see|hear) you"
    r"|(?:are you|you) (?:there|awake|listening)|can you hear me"
    r"|(?:you(?:'re| are)|that(?:'s| was)) (?:awesome|great|amazing|funny|cool|nice|good|brilliant)"
    r"|(?:okay|ok|alright|cool|nice|great|got it|i see)(?: cool| thanks)?"
    r"|never ?mind|forget it|what(?:'s| is) up|how(?:'s| is) it going"
    r")"
)

SMALL_TALK_SYSTEM = (
    "You are Dumbledore, a friendly voice assistant on the user's laptop. Answer the "
    "chit-chat in one short, warm sentence of at most 20 words. Do not claim to have done "
    "anything or to know any fact. No lists."
)

_TIME = re.compile(
    r"(?:what(?:'s| is) the time(?: now| right now)?|what time is it(?: now| right now)?"
    r"|what(?:'s| is) the time please|tell me the time|do you have the time)"
)
_DATE = re.compile(
    r"(?:what(?:'s| is) (?:the )?(?:date|day)(?: is it)?(?: today)?"
    r"|what day is it(?: today)?|what(?:'s| is) today(?:'s date)?|what is today)"
)

_BATTERY = re.compile(
    r"(?:how much battery(?: do i have| is there)?(?: left| remaining)?"
    r"|what(?:'s| is) (?:my|the) battery(?: level| percentage| status)?(?: now| right now)?"
    r"|what(?:'s| is) my battery at|battery (?:level|status|percentage)"
    r"|how(?:'s| is) (?:my|the) battery|is (?:my|the) laptop charging)"
)
_DISK = re.compile(
    r"(?:how much (?:disk |storage |drive )?space (?:do i have )?(?:is )?(?:left|free|available)"
    r"(?: on (?:my|the) (?:disk|drive|laptop|computer))?"
    r"|how much (?:disk|storage|drive) (?:space )?(?:do i have )?(?:left|free)"
    r"|how full is my (?:disk|drive|storage))"
)
POWER_SUPPLY = Path("/sys/class/power_supply")


def plain(text: str) -> str:
    """Lower case, no names or punctuation, single spaces."""
    lowered = text.lower()
    for name in NAMES:
        lowered = re.sub(rf"\b{name}\b", " ", lowered)
    return " ".join(re.sub(r"[^a-z' ]", " ", lowered).split())


def is_small_talk(text: str) -> bool:
    """True only when the whole sentence is plain chit-chat, with nothing else in it."""
    words = plain(text)
    return (
        bool(words)
        and len(words.split()) <= MAX_WORDS
        and bool(_SMALL_TALK.fullmatch(words))
    )


def clock_answer(text: str, now: datetime | None = None) -> str | None:
    """The time or date from the computer's clock, for exactly that question."""
    words = plain(text)
    moment = now or datetime.now().astimezone()
    if _TIME.fullmatch(words):
        return f"It's {moment:%-I:%M %p}."
    if _DATE.fullmatch(words):
        return f"It's {moment:%A}, {moment:%B} {moment.day}."
    return None


def battery_answer(text: str, root: Path | None = None) -> str | None:
    """The charge from the kernel's own report, for exactly that question."""
    if not _BATTERY.fullmatch(plain(text)):
        return None
    base = root or POWER_SUPPLY
    for folder in sorted(base.glob("BAT*")):
        try:
            level = int((folder / "capacity").read_text().strip())
            state = (folder / "status").read_text().strip().lower()
        except (OSError, ValueError):
            continue
        tail = {
            "charging": ", charging",
            "discharging": ", not charging",
            "full": ", full",
        }
        return f"The battery is at {level} percent{tail.get(state, '')}."
    return "This computer does not report a battery."


def disk_answer(text: str, folder: Path | None = None) -> str | None:
    """The free space on the disk that holds your files."""
    if not _DISK.fullmatch(plain(text)):
        return None
    try:
        usage = shutil.disk_usage(folder or Path.home())
    except OSError:
        return None
    free = usage.free / 1e9
    return f"{free:.0f} gigabytes are free, {usage.used / usage.total:.0%} used."


def instant_answer(text: str) -> str | None:
    """Anything the computer itself can answer exactly, with no model."""
    return clock_answer(text) or battery_answer(text) or disk_answer(text)


async def small_talk_reply(
    client, text: str, on_token: Callable[[str], None] | None = None
) -> str | None:
    """A short chit-chat answer from the small model, or None so the main model answers."""
    pieces: list[str] = []
    try:
        async for piece in client.chat_stream(
            [
                {"role": "system", "content": SMALL_TALK_SYSTEM},
                {"role": "user", "content": text.strip()},
            ],
            temperature=0.6,
        ):
            pieces.append(piece)
            if on_token:
                on_token(piece)
    except LLMError:
        return None
    reply = "".join(pieces).strip()
    # Anything odd is not worth saying aloud: let the main model answer instead.
    if not reply or len(reply) > 240 or any(ch in reply for ch in "{}[]<>`"):
        return None
    return reply
