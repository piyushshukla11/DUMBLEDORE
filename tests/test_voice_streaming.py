from __future__ import annotations

import threading
import time

from audio_fixtures import noise, tone
from test_voice_session import WAKE, FakeSTT, MarkerDetector, make, stream

from dumbledore.voice.chunker import SentenceChunker
from dumbledore.voice.streaming import StreamingSpeech


def chunks(*pieces: str) -> list[str]:
    chunker = SentenceChunker()
    out: list[str] = []
    for piece in pieces:
        out += chunker.feed(piece)
    return out + chunker.flush()


def test_sentences_come_out_as_soon_as_they_are_complete() -> None:
    chunker = SentenceChunker()
    assert chunker.feed("The build passed with no warnings") == []
    assert chunker.feed(". Next I would ") == ["The build passed with no warnings."]
    assert (
        chunker.feed("check the logs. ") == []
    )  # the end is not known until more arrives
    assert chunker.flush() == ["Next I would check the logs."]


def test_short_fragments_join_the_next_sentence() -> None:
    assert chunks("Yes. The tests all pass and nothing else changed.") == [
        "Yes. The tests all pass and nothing else changed."
    ]


def test_code_blocks_are_held_until_closed() -> None:
    chunker = SentenceChunker()
    out = chunker.feed("Here is the fix for the problem you had. ```py\nx = 1. ")
    assert out == ["Here is the fix for the problem you had."]
    assert chunker.feed("y = 2\n``` Done and dusted for now.") == []
    assert chunker.flush() == ["```py\nx = 1. y = 2\n``` Done and dusted for now."]


def test_a_long_run_without_a_full_stop_is_split_at_a_comma() -> None:
    text = "word " * 30 + "end, " + "more " * 20
    first = chunks(text)[0]
    assert first.endswith(",") and len(first) <= 230


class FakePlayback:
    def __init__(self, log: list[str], text: str, gate: threading.Event | None):
        self.log, self.text, self.gate = log, text, gate
        self.stopped = False

    def done(self) -> bool:
        return False

    def stop(self) -> None:
        self.stopped = True
        if self.gate:
            self.gate.set()

    def wait(self) -> bool:
        self.log.append(self.text)
        if self.gate:
            self.gate.wait(2)
        return True


def test_sentences_are_spoken_in_order() -> None:
    log: list[str] = []
    firsts: list[int] = []
    speech = StreamingSpeech(
        lambda t: FakePlayback(log, t, None), on_first=lambda: firsts.append(1)
    )
    for s in ("one", "two", "three"):
        speech.say(s)
    speech.finish()
    speech.join(2)
    assert log == ["one", "two", "three"] and speech.said == log and firsts == [1]


def test_cancel_stops_the_current_sentence_and_drops_the_rest() -> None:
    log: list[str] = []
    gate = threading.Event()
    speech = StreamingSpeech(lambda t: FakePlayback(log, t, gate))
    speech.say("one")
    speech.say("two")
    while not log:
        pass
    speech.cancel()
    speech.join(2)
    assert log == ["one"] and speech.idle


class StreamSpeaker:
    def __init__(self) -> None:
        self.log: list[str] = []

    def speak(self, text: str) -> bool:  # pragma: no cover
        raise AssertionError("start() expected")

    def start(self, text: str) -> FakePlayback:
        return FakePlayback(self.log, text, None)


def request_frames():
    return stream(WAKE, noise(500), tone(1000), noise(1500), noise(6000))


def test_answer_is_spoken_while_it_is_still_being_written() -> None:
    speaker = StreamSpeaker()

    def handler(text: str, on_text) -> str:
        on_text("The tests pass on this branch. ")
        on_text("Nothing else needs your attention right now. ")
        return "The tests pass on this branch. Nothing else needs your attention right now."

    session, statuses = make(request_frames(), speaker=speaker, stream_handler=handler)
    turn = session.run_once()
    assert turn is not None and turn.spoken and not turn.interrupted
    assert speaker.log == [
        "The tests pass on this branch.",
        "Nothing else needs your attention right now.",
    ]
    assert "speaking" in statuses


def test_a_reply_that_was_not_streamed_is_spoken_whole() -> None:
    speaker = StreamSpeaker()
    session, _ = make(
        request_frames(),
        speaker=speaker,
        stream_handler=lambda t, on_text: "Opened the browser for you.",
    )
    turn = session.run_once()
    assert turn is not None and turn.spoken
    assert speaker.log == ["Opened the browser for you."]


def test_wake_word_cuts_off_streamed_speech() -> None:
    gate = threading.Event()

    class Slow(StreamSpeaker):
        def start(self, text: str) -> FakePlayback:
            return FakePlayback(self.log, text, gate)

    speaker = Slow()
    release = threading.Event()

    def handler(text: str, on_text) -> str:
        on_text("This answer goes on for quite a while yet. ")
        release.wait(2)
        on_text("And on and on after that as well, friend. ")
        return "x"

    def frames():
        yield from stream(WAKE, noise(500), tone(1000), noise(1500))
        while not speaker.log:  # let the first sentence start before interrupting
            time.sleep(0.01)
        yield from stream(WAKE, noise(100))

    frames = frames()
    session, _ = make(frames, speaker=speaker, stream_handler=handler)
    threading.Timer(0.3, release.set).start()
    turn = session.run_once()
    assert turn is not None and turn.interrupted
    assert speaker.log == ["This answer goes on for quite a while yet."]


def test_a_failing_request_is_spoken_not_raised() -> None:
    speaker = StreamSpeaker()

    def handler(text: str, on_text) -> str:
        raise RuntimeError("model is down")

    session, _ = make(request_frames(), speaker=speaker, stream_handler=handler)
    turn = session.run_once()
    assert turn is not None and "model is down" in turn.reply
    assert speaker.log and "model is down" in speaker.log[0]


def test_without_a_stream_handler_nothing_changes() -> None:
    session, _ = make(request_frames(), speaker=StreamSpeaker(), transcriber=FakeSTT())
    assert MarkerDetector  # imported for the shared fixtures
    assert session.run_once() is not None


def slow_frames(extra: int = 40):
    yield from stream(WAKE, noise(500), tone(1000), noise(1500))
    for _ in range(extra):
        time.sleep(0.01)
        yield noise(80)[:2560]


def test_a_slow_answer_gets_a_short_spoken_filler_first() -> None:
    speaker = StreamSpeaker()
    release = threading.Event()

    def handler(text: str, on_text) -> str:
        release.wait(2)
        on_text("Everything passes on this branch right now. ")
        return "Everything passes on this branch right now."

    threading.Timer(0.25, release.set).start()
    session, _ = make(
        slow_frames(200),
        speaker=speaker,
        stream_handler=handler,
        ack_after_seconds=0.05,
    )
    turn = session.run_once()
    assert turn is not None and turn.spoken
    assert speaker.log == ["One moment.", "Everything passes on this branch right now."]


def test_a_quick_answer_gets_no_filler() -> None:
    speaker = StreamSpeaker()
    session, _ = make(
        request_frames(),
        speaker=speaker,
        stream_handler=lambda t, on: "Opened it.",
        ack_after_seconds=5.0,
    )
    session.run_once()
    assert speaker.log == ["Opened it."]


def test_a_filler_does_not_stand_in_for_an_unstreamed_reply() -> None:
    speaker = StreamSpeaker()
    release = threading.Event()

    def handler(text: str, on_text) -> str:
        release.wait(2)
        return "Done, the branch is clean."  # never arrived piece by piece

    threading.Timer(0.25, release.set).start()
    session, _ = make(
        slow_frames(200),
        speaker=speaker,
        stream_handler=handler,
        ack_after_seconds=0.05,
    )
    session.run_once()
    assert speaker.log == ["One moment.", "Done, the branch is clean."]
