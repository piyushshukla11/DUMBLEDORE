from __future__ import annotations

import difflib
import re
from collections.abc import Callable
from dataclasses import dataclass

from dumbledore.voice.endpoint import Endpointer, Outcome
from dumbledore.voice.stt import Transcriber

# The name must come at the start of what was said, so talk about the name does not wake it.
MAX_WORDS_BEFORE = 3
SIMILARITY = 0.75
MAX_PHRASE_SECONDS = 10.0


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower().replace("’", "'"))


def find_name(text: str, name: str) -> tuple[bool, str]:
    """Is the name said near the start? Returns (heard, what came after it).

    Speech to text spells an unusual name many ways ("dumble door", "dumbledor"),
    so words are compared by similarity, singly and in pairs.
    """
    target = name.lower()
    spoken = text.split()
    words = _words(text)
    best: tuple[float, int, int] | None = None  # (similarity, start, width)
    for i in range(min(MAX_WORDS_BEFORE + 1, len(words))):
        for width in (1, 2):
            part = "".join(words[i : i + width])
            # The first two letters must agree: "double door" is not "dumbledore".
            if len(part) < 4 or part[:2] != target[:2]:
                continue
            score = difflib.SequenceMatcher(None, part, target).ratio()
            if score >= SIMILARITY and (best is None or score > best[0]):
                best = (score, i, width)
    if best is None:
        return False, ""
    _, start, width = best
    return True, _after(spoken, start + width)


def _after(spoken: list[str], count: int) -> str:
    """The original words once `count` words have been used up (punctuation kept)."""
    used = 0
    for index, token in enumerate(spoken):
        used += len(_words(token))
        if used >= count:
            return " ".join(spoken[index + 1 :]).strip(" ,.:;!-")
    return ""


@dataclass
class NameDetector:
    """Wakes on a spoken name instead of a trained wake word.

    Whenever someone speaks, that short phrase is turned into text on this machine
    and checked for the name. The sound is only kept in memory until then, and
    nothing is saved. Anything said after the name in the same breath is kept in
    `carry` so "Dumbledore, open the browser" works in one go.
    """

    transcriber: Transcriber
    name: str = "dumbledore"
    silence_ms: int = 600
    carry: str = ""
    phrase_audio: bytes = b""  # what was said with the name, for the voice check
    last_heard: str = ""
    on_heard: Callable[[str], None] | None = None

    def __post_init__(self) -> None:
        self._ep = self._fresh()

    def _fresh(self) -> Endpointer:
        return Endpointer(
            silence_ms=self.silence_ms,
            max_seconds=MAX_PHRASE_SECONDS,
            no_speech_seconds=2.0,
        )

    def reset(self) -> None:
        self.carry = ""
        self.phrase_audio = b""
        self._ep = self._fresh()

    def process(self, frame: bytes) -> bool:
        if not self._ep.feed(frame):
            return False
        ep, self._ep = self._ep, self._fresh()
        if ep.outcome != Outcome.SPEECH:
            return False  # silence, or a speech too long to be someone addressing us
        audio = ep.audio()
        text = self.transcriber.transcribe(audio)
        self.last_heard = text
        if self.on_heard is not None and text:
            self.on_heard(text)
        heard, after = find_name(text, self.name)
        if heard:
            self.carry = after
            self.phrase_audio = audio
        return heard


__all__ = ["NameDetector", "find_name"]
