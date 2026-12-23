from __future__ import annotations

import queue
import re
import select
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dumbledore.tools.base import Risk, Tool, ToolRegistry
from dumbledore.voice.audio import FRAME_SAMPLES, frame_ms
from dumbledore.voice.chunker import SentenceChunker
from dumbledore.voice.endpoint import Outcome, record_utterance
from dumbledore.voice.speaker import MIN_SECONDS, seconds
from dumbledore.voice.streaming import StreamingSpeech
from dumbledore.voice.stt import Transcriber
from dumbledore.voice.tts import Playback, Speaker
from dumbledore.voice.wake import WakeDetector, wait_for_wake

# A short follow-up is trusted this long after the conversation passed the voice check.
TRUST_SHORT_SECONDS = 120.0

MUTE_FILE = "voice.mute"
FILLERS = ("One moment.", "On it.", "Let me check.")
# Skip the tail of the wake word itself so it is not heard as part of the request.
AFTER_WAKE_SKIP_MS = 400.0
# Words that end a conversation when they are all that was said. They may be mixed with
# polite filler ("okay, thank you very much") but not with a request.
CLOSERS = frozenset(
    {
        "thanks",
        "thank",
        "bye",
        "goodbye",
        "stop",
        "cancel",
        "dismiss",
        "away",
        "sleep",
        "nevermind",
        "close",
        "hide",
        "quit",
        "done",
    }
)
CLOSING_PHRASES = (
    "that's all",
    "that is all",
    "that will be all",
    "that's it",
    "all good",
    "i'm good",
    "i am good",
    "never mind",
    "go away",
    "good night",
    "see you",
    "stand down",
    "that's enough",
    "no thank",
)
FILLER = frozenset(
    [
        "okay",
        "ok",
        "yes",
        "yeah",
        "no",
        "nope",
        "so",
        "well",
        "very",
        "much",
        "you",
        "for",
        "now",
        "the",
        "that's",
        "that",
        "is",
        "all",
        "will",
        "be",
        "i'm",
        "im",
        "i",
        "am",
        "good",
        "fine",
        "great",
        "perfect",
        "nice",
        "please",
        "jarvis",
        "dumbledore",
        "thanks",
        "thank",
        "it",
        "nothing",
        "else",
        "more",
        "go",
        "to",
        "a",
        "bit",
        "really",
        "just",
        "right",
        "sir",
        "buddy",
        "my",
        "friend",
    ]
)
GOODBYE = "Goodbye."


def is_dismissal(text: str) -> bool:
    """Is this only a way of saying the conversation is over?"""
    lowered = text.lower().replace("\u2019", "'")
    words = re.findall(r"[a-z']+", lowered)
    if not words or len(words) > 9:
        return False
    sentence = " ".join(words)
    if not (
        any(w in CLOSERS for w in words)
        or any(phrase in sentence for phrase in CLOSING_PHRASES)
    ):
        return False
    rest = [w for w in words if w not in FILLER and w not in CLOSERS]
    for phrase in CLOSING_PHRASES:
        if phrase in sentence:
            rest = [w for w in rest if w not in phrase.split()]
    return not rest


# Added after what was heard, so the instructions before it stay the same on every request
# (the model server reuses its work on those; see README).
SPOKEN_NOTE = (
    "(This request was spoken and turned into text, so words may be misheard. Reply in "
    "one or two short sentences that read well aloud, without links, lists or code. "
    "Use the earlier conversation to work out what words like it, that or the file "
    "mean. If the words still do not make sense as a request, ask what was meant "
    "instead of doing anything. You are the computer assistant called Dumbledore, not "
    "the wizard from the books.)"
)


def spoken_request(text: str) -> str:
    """What the model is given for a spoken request: the words, then the note."""
    return f"{text.strip()}\n\n{SPOKEN_NOTE}"


def mute_path(data_dir: Path) -> Path:
    return Path(data_dir) / MUTE_FILE


def is_muted(data_dir: Path) -> bool:
    return mute_path(data_dir).exists()


def set_muted(data_dir: Path, muted: bool) -> None:
    path = mute_path(data_dir)
    if muted:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        path.write_text("muted\n", encoding="utf-8")
    else:
        path.unlink(missing_ok=True)


def voice_registry(
    registry: ToolRegistry, *, allow_actions: bool = False
) -> ToolRegistry:
    """Tools a voice request may use. Sound from the room is not a trusted source,
    so shell commands and desktop control are left out unless asked for."""
    if allow_actions:
        return registry

    def keep(tool: Tool[Any]) -> bool:
        if getattr(tool, "needs_terminal", False):
            return False  # runs project code: only from the user's own terminal
        if getattr(tool, "is_plugin", False):
            return False  # third-party code is never reachable by voice by default
        return tool.risk != Risk.DESTRUCTIVE and tool.name != "run_command"

    return registry.filtered(keep)


_YES = {
    "yes",
    "yeah",
    "yep",
    "yup",
    "sure",
    "ok",
    "okay",
    "confirm",
    "confirmed",
    "affirmative",
    "proceed",
}
_YES_PHRASES = ("do it", "go ahead", "go for it", "of course")
_NO = {
    "no",
    "nope",
    "nah",
    "don't",
    "dont",
    "stop",
    "cancel",
    "wait",
    "never",
    "not",
    "negative",
    "abort",
}


def heard_yes(text: str) -> bool:
    """A clear yes, and nothing that sounds like no. Anything unclear is a no."""
    words = re.sub(r"[^a-z' ]", " ", text.lower()).split()
    if not words or len(words) > 6 or any(word in _NO for word in words):
        return False
    joined = " ".join(words)
    return words[0] in _YES or any(joined.startswith(p) for p in _YES_PHRASES)


def typed_confirm(
    prompt: str,
    *,
    timeout: float = 30.0,
    stream: Any = None,
    out: Callable[[str], object] = print,
) -> bool:
    """Ask on the keyboard. Silence or anything but y/yes means no."""
    stream = stream or sys.stdin
    out(f"{prompt} [y/N] (answer on the keyboard, {timeout:g}s) ")
    ready, _, _ = select.select([stream], [], [], timeout)
    if not ready:
        out("No answer, treating that as no.")
        return False
    return stream.readline().strip().lower() in {"y", "yes"}


@dataclass
class Turn:
    heard: str
    reply: str
    spoken: bool
    interrupted: bool = False
    timed_out: bool = False  # a follow-up window passed with nothing said
    denied: bool = False  # not the enrolled voice
    dismissed: bool = False  # "thanks", "stop": the conversation is over


class VoiceSession:
    """wake word -> record one request -> transcribe -> answer -> speak."""

    def __init__(
        self,
        *,
        frames: Iterator[bytes],
        detector: WakeDetector,
        transcriber: Transcriber,
        handler: Callable[[str], str],
        speaker: Speaker | None = None,
        silence_ms: int = 900,
        max_seconds: float = 20.0,
        follow_up_seconds: float = 0.0,
        ack_after_seconds: float = 0.0,
        stay_active: bool = False,
        session_timeout_minutes: float = 0.0,
        is_muted: Callable[[], bool] = lambda: False,
        should_stop: Callable[[], bool] = lambda: False,
        on_status: Callable[[str], None] = lambda _s: None,
        stream_handler: Callable[[str, Callable[[str], None]], str] | None = None,
        verifier: Callable[[bytes], bool] | None = None,
        denied_message: str = "Access denied.",
    ) -> None:
        self._frames = frames
        self._detector = detector
        self._transcriber = transcriber
        self._handler = handler
        self._stream_handler = stream_handler
        self._verifier = verifier
        self._verified_at: float | None = (
            None  # when this conversation last passed the voice check
        )
        self._denied_message = denied_message
        self._speaker = speaker
        self._silence_ms = silence_ms
        self._max_seconds = max_seconds
        self._follow_up_seconds = follow_up_seconds
        self._ack_after = ack_after_seconds
        self._stay_active = stay_active
        self._timeout = session_timeout_minutes * 60
        self.active = False
        self._acks = 0
        self._is_muted = is_muted
        self._should_stop = should_stop
        self._status = on_status
        self._resume = False
        # Spoken approvals asked from the request's thread while this one reads the mic.
        self._asks: queue.Queue[tuple[str, threading.Event, dict[str, bool]]] = (
            queue.Queue()
        )
        self._ask_lock = threading.Lock()
        self._relay_asks = False
        self._asks_closed = False

    @property
    def can_confirm(self) -> bool:
        """Spoken approval needs a voice to ask with and the voice lock to check the answer."""
        return self._speaker is not None and self._verifier is not None

    def confirm(self, question: str) -> bool:
        """Ask aloud and wait for the owner's spoken yes. Silence, no, or another voice is no.

        Called from the thread working on the request. While an answer is being spoken the
        microphone belongs to the main loop, so the question is handed to it."""
        if not self.can_confirm:
            return False
        with self._ask_lock:
            if self._asks_closed:
                return False  # the request was interrupted or stopped
            if self._relay_asks:
                done, box = threading.Event(), {"yes": False}
                self._asks.put((question, done, box))
            else:
                done = None
        if done is None:
            return self._ask_aloud(question)
        done.wait()
        return box["yes"]

    def _ask_aloud(self, question: str) -> bool:
        self._status("speaking")
        self._speaker.speak(question)  # type: ignore[union-attr]
        self._status("asking")
        audio, outcome = record_utterance(
            self._frames,
            silence_ms=self._silence_ms,
            max_seconds=8.0,
            on_speech=lambda: self._status("hearing"),
            no_speech_seconds=8.0,
        )
        if outcome == Outcome.NO_SPEECH or not audio:
            self._speaker.speak("No answer, so I won't.")  # type: ignore[union-attr]
            return False
        self._status("thinking")
        if not self._verifier(audio):  # type: ignore[misc]
            self._deny()
            return False
        yes = heard_yes(self._transcriber.transcribe(audio))
        if not yes:
            self._speaker.speak("Okay, I won't.")  # type: ignore[union-attr]
        return yes

    def _close_asks(self) -> None:
        """No more questions for this request: anything still waiting is a no."""
        with self._ask_lock:
            self._asks_closed = True
            self._relay_asks = False
            while not self._asks.empty():
                _q, done, box = self._asks.get_nowait()
                box["yes"] = False
                done.set()

    def _skip(self, ms: float) -> None:
        for _ in range(int(ms / frame_ms(FRAME_SAMPLES))):
            if next(self._frames, None) is None:
                return

    def _can_interrupt(self) -> bool:
        """Listen for the wake word while thinking and speaking?

        Only with a cheap detector. A spoken name means turning sound into text, which
        here would mostly transcribe Dumbledore's own voice from the speakers and take
        processor time the language model needs. The microphone is still read, so no
        old sound piles up."""
        return bool(getattr(self._detector, "cheap", True))

    def _speak(self, reply: str) -> tuple[bool, bool]:
        """Say the reply. Returns (spoken, interrupted).

        The wake word is listened for while speaking, so saying it cuts the
        voice off. Loudness is not used: the speaker's own sound would trigger it.
        """
        start = getattr(self._speaker, "start", None)
        if start is None:
            return self._speaker.speak(reply), False
        playback: Playback | None = start(reply)
        if playback is None:
            return False, False
        self._detector.reset()
        barge_in = self._can_interrupt()
        for frame in self._frames:
            if playback.done() or self._should_stop():
                break
            if barge_in and not self._is_muted() and self._detector.process(frame):
                playback.stop()
                return True, True
        else:
            playback.stop()  # the audio source ended
            return True, False
        playback.stop() if self._should_stop() else playback.wait()
        return True, False

    def _answer_while_speaking(self, text: str) -> tuple[str, bool, bool]:
        """Work out the answer in the background and start speaking it as it arrives.

        The microphone is read all the while, so the wake word still cuts the voice
        off, and no old sound piles up while the model is thinking.
        """
        speech = StreamingSpeech(
            self._speaker.start,  # type: ignore[union-attr]
            on_first=lambda: self._status("speaking"),
        )
        chunker = SentenceChunker()
        out: dict[str, str] = {}
        cancelled = threading.Event()

        def on_text(piece: str) -> None:
            if not cancelled.is_set():
                for sentence in chunker.feed(piece):
                    speech.say(sentence)

        def work() -> None:
            try:
                out["reply"] = self._stream_handler(text, on_text) or ""  # type: ignore[misc]
            except Exception as exc:  # noqa: BLE001 - the voice loop must survive a failed request
                out["reply"] = f"Sorry, that failed. {exc}"
            if not cancelled.is_set():
                for sentence in chunker.flush():
                    speech.say(sentence)
                if not speech.queued and out["reply"]:
                    speech.say(out["reply"])  # nothing arrived piece by piece
            speech.finish()

        with self._ask_lock:
            self._relay_asks, self._asks_closed = True, False
        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        interrupted = False
        self._detector.reset()
        barge_in = self._can_interrupt()
        began = time.monotonic()
        acked = False
        for frame in self._frames:
            if not worker.is_alive() and speech.idle:
                break
            if (speech.quiet or speech.idle) and not self._asks.empty():
                question, done, box = self._asks.get_nowait()
                box["yes"] = self._ask_aloud(question)
                done.set()
                acked = True  # no "one moment" after the owner just answered
                continue
            # A slow answer: say something short so it is clear the request was heard.
            if (
                self._ack_after > 0
                and not acked
                and not speech.queued
                and time.monotonic() - began >= self._ack_after
            ):
                acked = True
                speech.say(FILLERS[self._acks % len(FILLERS)], filler=True)
                self._acks += 1
            if self._should_stop():
                break
            if barge_in and not self._is_muted() and self._detector.process(frame):
                interrupted = True
                break
        cancelled.set()
        if interrupted or self._should_stop():
            speech.cancel()
            self._close_asks()
        else:
            with self._ask_lock:  # from now on the worker asks itself: the mic is free
                self._relay_asks = False
            while worker.is_alive():  # but answer what it already handed over
                if not self._asks.empty():
                    question, done, box = self._asks.get_nowait()
                    box["yes"] = self._ask_aloud(question)
                    done.set()
                worker.join(timeout=0.05)
        worker.join()
        self._close_asks()
        speech.join()
        return out.get("reply", ""), bool(speech.said), interrupted

    def run_once(
        self, *, skip_wake: bool = False, follow_up: bool = False
    ) -> Turn | None:
        if not skip_wake and not follow_up:
            self._status("waiting")
            self._detector.reset()
            heard_wake = wait_for_wake(
                self._frames,
                self._detector,
                is_muted=self._is_muted,
                should_stop=self._should_stop,
            )
            if not heard_wake:
                return None
            # A spoken name ends with a pause, so nothing of it is left to skip.
            if not hasattr(self._detector, "carry"):
                self._skip(AFTER_WAKE_SKIP_MS)
            self.active = True

        if not follow_up:
            self._verified_at = None  # a new conversation proves the voice again

        # With a spoken name, what came right after it is already the request.
        carry = "" if follow_up else str(getattr(self._detector, "carry", "") or "")
        if carry:
            self._status("thinking")
            phrase = bytes(getattr(self._detector, "phrase_audio", b"") or b"")
            return self._respond(self._hear_again(carry, phrase), phrase)

        self._status("follow-up" if follow_up else "listening")
        audio, outcome = record_utterance(
            self._frames,
            silence_ms=self._silence_ms,
            max_seconds=self._max_seconds,
            on_speech=lambda: self._status("hearing"),
            **({"no_speech_seconds": self._follow_up_seconds} if follow_up else {}),
        )
        if outcome == Outcome.NO_SPEECH or not audio:
            if follow_up:
                return Turn("", "", False, timed_out=True)
            self._status("heard nothing")
            return Turn("", "", False)

        self._status("thinking")
        text = self._transcriber.transcribe(audio)
        if not text:
            self._status("could not make out any words")
            return Turn("", "", False)
        return self._respond(text, audio, follow_up)  # the recording is never kept

    def _hear_again(self, carry: str, phrase: bytes) -> str:
        """The request said in one breath with the name, from the main speech model.

        The name listener uses a small, fast model so it can run on every phrase; the
        words after the name deserve the better one. Falls back to the first reading
        when the name is not found again."""
        find = getattr(self._detector, "request_in", None)
        if not phrase or find is None or getattr(self._detector, "final", False):
            return carry
        better = find(self._transcriber.transcribe(phrase))
        return better if better else carry

    def _deny(self) -> Turn:
        """Someone other than the enrolled voice asked for something."""
        self._status("denied")
        spoken = False
        if self._speaker is not None:
            spoken = self._speaker.speak(self._denied_message)
        else:
            time.sleep(1.0)  # long enough for the orb to show it
        # Nothing the stranger said is kept or shown.
        return Turn("", self._denied_message, spoken, denied=True)

    def _short_follow_up(self, audio: bytes, follow_up: bool) -> bool:
        """A follow-up too short to judge (\"open it\"), soon after this conversation passed
        the voice check, is let through: refusing it denied the owner over and over.
        Spoken approvals do not use this: their yes is always checked."""
        return (
            follow_up
            and self._verified_at is not None
            and seconds(audio) < MIN_SECONDS
            and time.monotonic() - self._verified_at <= TRUST_SHORT_SECONDS
        )

    def _respond(self, text: str, audio: bytes = b"", follow_up: bool = False) -> Turn:
        """Answer one request, given as text, and speak the reply."""
        if is_dismissal(text):
            self.active = False
            spoken = False
            if self._speaker is not None:
                self._status("speaking")
                spoken = self._speaker.speak(GOODBYE)
            return Turn(text, GOODBYE if spoken else "", spoken, dismissed=True)
        if self._verifier is not None:
            if self._verifier(audio):
                self._verified_at = time.monotonic()
            elif not self._short_follow_up(audio, follow_up):
                return self._deny()

        if self._stream_handler is not None and hasattr(self._speaker, "start"):
            reply, spoken, interrupted = self._answer_while_speaking(text)
            self._resume = interrupted
            return Turn(text, reply, spoken, interrupted)

        with self._ask_lock:
            self._relay_asks, self._asks_closed = False, False
        reply = self._handler(text)
        spoken = interrupted = False
        if self._speaker is not None and reply:
            self._status("speaking")
            spoken, interrupted = self._speak(reply)
        self._resume = interrupted
        return Turn(text, reply, spoken, interrupted)

    def run(self, max_turns: int | None = None) -> list[Turn]:
        turns: list[Turn] = []
        self._resume = False
        follow_up = False
        last_active = time.monotonic()
        while not self._should_stop() and (max_turns is None or len(turns) < max_turns):
            # After an interruption the wake word was just said: listen right away.
            turn = self.run_once(skip_wake=self._resume, follow_up=follow_up)
            if turn is None:
                break
            if not turn.timed_out:
                turns.append(turn)
            if turn.heard or turn.reply:
                last_active = time.monotonic()
            if turn.dismissed:
                follow_up = False
            elif self._stay_active and self.active:
                # Stay on screen and keep listening until told to go away. A stranger
                # being denied does not end the owner's session.
                follow_up = not (
                    self._timeout > 0 and time.monotonic() - last_active > self._timeout
                )
                if not follow_up:
                    self.active = False
            else:
                follow_up = (
                    self._follow_up_seconds > 0
                    and bool(turn.heard)
                    and bool(turn.reply)
                    and not turn.denied
                    and not turn.interrupted
                )
        return turns
