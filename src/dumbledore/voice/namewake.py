from __future__ import annotations

import difflib
import json
import re
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from dumbledore.voice.audio import frame_ms, rms_db
from dumbledore.voice.endpoint import Outcome, record_utterance
from dumbledore.voice.stt import Transcriber

# The name must come at the start of what was said, so talk about the name does not wake it.
MAX_WORDS_BEFORE = 3
SIMILARITY = 0.75
SOUND_SIMILARITY = 0.72
MAX_PHRASE_SECONDS = 10.0


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower().replace("\u2019", "'"))


def skeleton(word: str) -> str:
    """The consonants of a word, which survive mishearing better than the vowels:
    "dumbledore", "dumber door" and "double door" all keep a d, b/m, l or r, d, r."""
    letters = re.sub(r"[^a-z]", "", word.lower()).replace("ph", "f")
    letters = re.sub(r"[aeiouyhw]", "", letters)
    return re.sub(r"(.)\1+", r"\1", letters)


def normalise(text: str) -> str:
    return " ".join(_words(text))


def find_name(
    text: str, name: str, aliases: frozenset[str] = frozenset()
) -> tuple[bool, str]:
    """Is the name said near the start? Returns (heard, what came after it).

    Speech to text spells an unusual name many ways, so a few ways of matching are
    tried: the spellings the user's own voice produced when they calibrated, close
    spelling, and close consonants.
    """
    target = name.lower()
    target_skeleton = skeleton(target)
    spoken = text.split()
    words = _words(text)
    best: tuple[float, int, int] | None = None  # (score, start, width)
    for i in range(min(MAX_WORDS_BEFORE + 1, len(words))):
        for width in (1, 2, 3):
            part = "".join(words[i : i + width])
            if len(part) < 3:
                continue
            spaced = " ".join(words[i : i + width])
            score = 0.0
            if spaced in aliases or part in aliases:
                score = 1.0
            elif width <= 2 and len(part) >= 4:
                if part[:2] == target[:2]:
                    spelling = difflib.SequenceMatcher(None, part, target).ratio()
                    if spelling >= SIMILARITY:
                        score = spelling
                if part[0] == target[0] and len(skeleton(part)) >= 3:
                    sound = difflib.SequenceMatcher(
                        None, skeleton(part), target_skeleton
                    ).ratio()
                    if sound >= SOUND_SIMILARITY:
                        score = max(score, sound)
            if score and (best is None or score > best[0]):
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


class PhraseSegmenter:
    """Cuts a stream of frames into spoken phrases, by loudness.

    The room's background level is tracked continuously from recent quiet frames and is
    never restarted, so a phrase that begins at any moment (even right after the last
    one) is heard from its very first sound. A few frames from before the speech was
    noticed are kept, so the start of a word is not clipped.
    """

    def __init__(
        self,
        silence_ms: int = 500,
        max_seconds: float = MAX_PHRASE_SECONDS,
        min_speech_ms: int = 160,
        pre_roll_frames: int = 6,
        margin_db: float = 12.0,
        min_threshold_db: float = -45.0,
        max_threshold_db: float = -25.0,
    ) -> None:
        self.silence_ms = silence_ms
        self.max_ms = max_seconds * 1000
        self.min_speech_ms = min_speech_ms
        self.margin_db = margin_db
        self.min_threshold_db = min_threshold_db
        self.max_threshold_db = max_threshold_db
        self._pre_roll: deque[bytes] = deque(maxlen=pre_roll_frames)
        self._floor: deque[float] = deque(maxlen=40)  # about three seconds of quiet
        self._audio: list[bytes] = []
        self._speaking = False
        self._holding = False  # after a phrase that ran on: wait for a real pause
        self._loud_ms = 0.0
        self._quiet_ms = 0.0
        self._elapsed_ms = 0.0

    @property
    def threshold_db(self) -> float:
        if not self._floor:
            return self.min_threshold_db
        middle = sorted(self._floor)[len(self._floor) // 2]
        return min(
            self.max_threshold_db, max(self.min_threshold_db, middle + self.margin_db)
        )

    def reset(self) -> None:
        """Forget any phrase in progress. The room's noise level is kept."""
        self._pre_roll.clear()
        self._audio = []
        self._speaking = False
        self._holding = False
        self._loud_ms = self._quiet_ms = self._elapsed_ms = 0.0

    def feed(self, frame: bytes) -> bytes | None:
        """Add a frame. Returns a finished phrase, or None."""
        step = frame_ms(len(frame) // 2)
        level = rms_db(frame)
        loud = level > self.threshold_db
        if self._holding:
            self._quiet_ms = 0.0 if loud else self._quiet_ms + step
            if self._quiet_ms >= self.silence_ms:
                self._holding = False
                self._quiet_ms = 0.0
            return None
        if not self._speaking:
            if not loud:
                self._floor.append(level)  # only quiet frames teach the floor
            self._pre_roll.append(frame)
            self._loud_ms = self._loud_ms + step if loud else 0.0
            if self._loud_ms >= self.min_speech_ms:
                self._speaking = True
                self._audio = list(self._pre_roll)
                self._quiet_ms = 0.0
                self._elapsed_ms = step * len(self._audio)
            return None
        self._audio.append(frame)
        self._elapsed_ms += step
        self._quiet_ms = 0.0 if loud else self._quiet_ms + step
        if self._quiet_ms >= self.silence_ms:
            audio = b"".join(self._audio)
            self.reset()
            return audio
        if self._elapsed_ms >= self.max_ms:
            # Too long to be someone addressing us. Ignore the rest until they pause, so
            # the middle of a long speech is not mistaken for a new phrase.
            self.reset()
            self._holding = True
        return None


@dataclass
class NameDetector:
    """Wakes on a spoken name instead of a trained wake word.

    Whenever someone speaks, that short phrase is turned into text on this machine
    and checked for the name. The sound is only kept in memory until then, and
    nothing is saved. Anything said after the name in the same breath is kept in
    `carry` so "Dumbledore, open the browser" works in one go.
    """

    # Too costly to run while the assistant is thinking or speaking (see VoiceSession).
    cheap = False

    transcriber: Transcriber
    name: str = "dumbledore"
    silence_ms: int = 500
    aliases: frozenset[str] = frozenset()  # spellings this user's voice produces
    carry: str = ""
    phrase_audio: bytes = b""  # what was said with the name, for the voice check
    last_heard: str = ""
    on_heard: Callable[[str], None] | None = None
    # True when the transcriber is the main speech model: what it heard after the name
    # is already the request, with nothing to hear again.
    final: bool = False

    def __post_init__(self) -> None:
        self._seg = PhraseSegmenter(silence_ms=self.silence_ms)

    def reset(self) -> None:
        self.carry = ""
        self.phrase_audio = b""
        self._seg.reset()

    def request_in(self, text: str) -> str | None:
        """What follows the name in `text`, or None when the name is not in it."""
        heard, after = find_name(text, self.name, self.aliases)
        return after if heard else None

    def process(self, frame: bytes) -> bool:
        audio = self._seg.feed(frame)
        if audio is None:
            return False
        text = self.transcriber.transcribe(audio)
        self.last_heard = text
        if self.on_heard is not None and text:
            self.on_heard(text)
        heard, after = find_name(text, self.name, self.aliases)
        if heard:
            self.carry = after
            self.phrase_audio = audio
        return heard


ALIASES_FILE = "wake_aliases.json"


def aliases_path(data_dir: Path) -> Path:
    return Path(data_dir) / ALIASES_FILE


def load_aliases(data_dir: Path) -> frozenset[str]:
    try:
        raw = json.loads(aliases_path(data_dir).read_text(encoding="utf-8"))
        return frozenset(normalise(str(x)) for x in raw if str(x).strip())
    except (OSError, ValueError, TypeError):
        return frozenset()


def save_aliases(data_dir: Path, aliases: set[str] | frozenset[str]) -> Path:
    path = aliases_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.write_text(json.dumps(sorted(aliases)), encoding="utf-8")
    return path


def calibrate(
    frames: Iterator[bytes],
    transcriber: Transcriber,
    name: str = "dumbledore",
    *,
    rounds: int = 6,
    say: Callable[[str], object] = print,
) -> set[str]:
    """Hear the owner say the name a few times and remember how it was written down.

    Speech to text writes the same voice the same wrong way again and again
    ("Dumberdoo"), so remembering those spellings makes the name work for that voice.
    """
    found: set[str] = set()
    letter = name.lower()[0]
    for number in range(1, rounds + 1):
        say(f"[{number}/{rounds}] Say just: {name.capitalize()}")
        audio, outcome = record_utterance(frames, silence_ms=700, no_speech_seconds=8)
        if outcome != Outcome.SPEECH:
            say("I did not hear anything. Next one.")
            continue
        written = normalise(transcriber.transcribe(audio))
        del audio  # the recording is never kept
        if written and written[0] == letter and len(written.split()) <= 3:
            found.add(written)
            say(f"  heard as: {written}")
        else:
            say(f"  heard as: {written or '(nothing)'}  (not kept)")
    return found


__all__ = [
    "NameDetector",
    "PhraseSegmenter",
    "aliases_path",
    "calibrate",
    "find_name",
    "load_aliases",
    "save_aliases",
    "skeleton",
]
