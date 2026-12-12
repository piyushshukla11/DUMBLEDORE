"""Answers that need no big model: the clock, and chit-chat for a small one.

A very small model (about 0.5 billion parameters) is quick but cannot be trusted with facts
or tools: measured here it made up the time and picked the wrong tool for several plain
requests, and as a judge of what is small talk it let 13 of 30 real requests through. So it
is only ever given sentences that match a strict list of greetings and thanks, word for
word, and it gets no tools. Anything else, or any doubt, goes to the main model.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime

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
