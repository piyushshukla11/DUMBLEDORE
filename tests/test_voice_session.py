from __future__ import annotations

import io
from pathlib import Path

from audio_fixtures import noise, tone

from dumbledore.tools.base import Risk, Tool, ToolRegistry, ToolResult
from dumbledore.voice.audio import FRAME_BYTES, split_frames
from dumbledore.voice.session import (
    VoiceSession,
    is_muted,
    set_muted,
    typed_confirm,
    voice_registry,
)

WAKE = b"\x07" * FRAME_BYTES


class MarkerDetector:
    """Fires on the frame filled with 0x07 bytes."""

    def __init__(self) -> None:
        self.resets = 0

    def process(self, frame: bytes) -> bool:
        return frame == WAKE

    def reset(self) -> None:
        self.resets += 1


class FakeSTT:
    def __init__(self, text: str = "what time is it") -> None:
        self.text = text
        self.heard: list[int] = []

    def transcribe(self, pcm: bytes) -> str:
        self.heard.append(len(pcm))
        return self.text


class FakeSpeaker:
    def __init__(self) -> None:
        self.said: list[str] = []

    def speak(self, text: str) -> bool:
        self.said.append(text)
        return True


def stream(*parts: bytes):
    return iter(
        [f for part in parts for f in (split_frames(part) if part != WAKE else [WAKE])]
    )


def make(frames, **kw):
    statuses: list[str] = []
    session = VoiceSession(
        frames=frames,
        detector=kw.pop("detector", MarkerDetector()),
        transcriber=kw.pop("transcriber", FakeSTT()),
        handler=kw.pop("handler", lambda t: f"you said {t}"),
        on_status=statuses.append,
        **kw,
    )
    return session, statuses


def test_full_turn() -> None:
    speaker = FakeSpeaker()
    frames = stream(noise(800), WAKE, noise(500), tone(1000), noise(1500))
    session, statuses = make(frames, speaker=speaker)
    turn = session.run_once()
    assert turn is not None and turn.heard == "what time is it"
    assert turn.reply == "you said what time is it" and turn.spoken
    assert speaker.said == [turn.reply]
    assert statuses == ["waiting", "listening", "hearing", "thinking", "speaking"]


def test_nothing_said_after_wake() -> None:
    called: list[str] = []
    session, statuses = make(
        stream(WAKE, noise(9000)), handler=lambda t: called.append(t) or "x"
    )
    turn = session.run_once()
    assert turn is not None and turn.heard == "" and called == []
    assert "heard nothing" in statuses


def test_unintelligible_audio_does_not_reach_the_agent() -> None:
    called: list[str] = []
    session, _ = make(
        stream(WAKE, noise(500), tone(800), noise(1500)),
        transcriber=FakeSTT(""),
        handler=lambda t: called.append(t) or "x",
    )
    turn = session.run_once()
    assert turn is not None and turn.heard == "" and called == []


def test_no_wake_word_means_nothing_is_transcribed() -> None:
    stt = FakeSTT()
    session, _ = make(stream(noise(1000), tone(1000)), transcriber=stt)
    assert session.run_once() is None and stt.heard == []


def test_muted_session_ignores_even_the_wake_word() -> None:
    stt = FakeSTT()
    det = MarkerDetector()
    session, _ = make(
        stream(WAKE, tone(1000)), detector=det, transcriber=stt, is_muted=lambda: True
    )
    assert session.run_once() is None and stt.heard == []


def test_wake_word_tail_is_skipped() -> None:
    stt = FakeSTT()
    # loud audio right after the wake frame must not be treated as the request
    frames = stream(noise(400), WAKE, tone(400), noise(500), tone(800), noise(1500))
    session, _ = make(frames, transcriber=stt)
    session.run_once()
    assert stt.heard and stt.heard[0] < 2100 * 32  # the 400 ms tail was dropped


def test_no_speaker_still_returns_reply() -> None:
    session, _ = make(stream(WAKE, noise(500), tone(800), noise(1500)))
    turn = session.run_once()
    assert turn is not None and turn.reply and not turn.spoken


def test_run_stops_when_source_ends_or_max_turns() -> None:
    frames = stream(
        WAKE,
        noise(500),
        tone(800),
        noise(1500),
        WAKE,
        noise(500),
        tone(800),
        noise(1500),
    )
    session, _ = make(frames)
    assert len(session.run(max_turns=1)) == 1
    session2, _ = make(
        stream(
            WAKE,
            noise(500),
            tone(800),
            noise(1500),
            WAKE,
            noise(500),
            tone(800),
            noise(1500),
        )
    )
    assert len(session2.run()) == 2


def test_mute_file(tmp_path: Path) -> None:
    assert not is_muted(tmp_path / "d")
    set_muted(tmp_path / "d", True)
    assert is_muted(tmp_path / "d")
    set_muted(tmp_path / "d", False)
    assert not is_muted(tmp_path / "d")


class T(Tool):
    args_model = ToolResult  # unused

    def __init__(self, name: str, risk: Risk) -> None:
        self.name, self.risk, self.description = name, risk, name

    async def run(self, args):  # pragma: no cover
        return ToolResult(ok=True)


def test_voice_registry_drops_dangerous_tools_by_default() -> None:
    reg = ToolRegistry()
    for name, risk in [
        ("read_file", Risk.READ),
        ("add_reminder", Risk.WRITE),
        ("run_command", Risk.WRITE),
        ("desktop_click", Risk.DESTRUCTIVE),
    ]:
        reg.register(T(name, risk))
    names = {t.name for t in voice_registry(reg).list_tools()}
    assert names == {"read_file", "add_reminder"}
    assert {t.name for t in voice_registry(reg, allow_actions=True).list_tools()} == {
        "read_file", "add_reminder", "run_command", "desktop_click",
    }  # fmt: skip


class FakeStdin(io.StringIO):
    def fileno(self) -> int:  # select needs a real fd, so tests patch select instead
        return 0


def test_typed_confirm(monkeypatch) -> None:
    import dumbledore.voice.session as mod

    out: list[str] = []
    monkeypatch.setattr(mod.select, "select", lambda r, w, x, t: (r, [], []))
    assert typed_confirm("ok?", stream=FakeStdin("yes\n"), out=out.append)
    assert typed_confirm("ok?", stream=FakeStdin("Y\n"), out=out.append)
    assert not typed_confirm("ok?", stream=FakeStdin("sure\n"), out=out.append)
    assert not typed_confirm("ok?", stream=FakeStdin("\n"), out=out.append)
    monkeypatch.setattr(mod.select, "select", lambda r, w, x, t: ([], [], []))
    assert not typed_confirm("ok?", stream=FakeStdin("y\n"), out=out.append)
    assert any("No answer" in line for line in out)


def test_voice_registry_never_offers_plugin_tools_by_default() -> None:
    plugin_tool = T("demo__echo", Risk.WRITE)
    plugin_tool.is_plugin = True  # type: ignore[attr-defined]
    reg = ToolRegistry()
    reg.register(plugin_tool)
    reg.register(T("read_file", Risk.READ))
    assert {t.name for t in voice_registry(reg).list_tools()} == {"read_file"}
    assert "demo__echo" in {
        t.name for t in voice_registry(reg, allow_actions=True).list_tools()
    }


class FakePlayback:
    def __init__(self, frames_until_done: int = 10_000) -> None:
        self.left = frames_until_done
        self.stopped = False
        self.waited = False

    def done(self) -> bool:
        self.left -= 1
        return self.left < 0

    def stop(self) -> None:
        self.stopped = True

    def wait(self) -> bool:
        self.waited = True
        return True


class CutOffSpeaker:
    def __init__(self, playback: FakePlayback) -> None:
        self.playback = playback
        self.said: list[str] = []

    def speak(self, text: str) -> bool:  # pragma: no cover - start() is used
        raise AssertionError("should use start()")

    def start(self, text: str) -> FakePlayback:
        self.said.append(text)
        return self.playback


def test_wake_word_while_speaking_cuts_the_voice_off() -> None:
    playback = FakePlayback()
    speaker = CutOffSpeaker(playback)
    frames = stream(
        noise(800), WAKE, noise(500), tone(1000), noise(1500), noise(400), WAKE
    )
    session, _ = make(frames, speaker=speaker)
    turn = session.run_once()
    assert turn is not None and turn.spoken and turn.interrupted
    assert playback.stopped and speaker.said == [turn.reply]


def test_speech_that_finishes_is_not_interrupted() -> None:
    playback = FakePlayback(frames_until_done=3)
    speaker = CutOffSpeaker(playback)
    frames = stream(noise(800), WAKE, noise(500), tone(1000), noise(1500), noise(3000))
    session, _ = make(frames, speaker=speaker)
    turn = session.run_once()
    assert turn is not None and turn.spoken and not turn.interrupted
    assert playback.waited and not playback.stopped


def test_after_an_interruption_the_next_request_needs_no_wake_word() -> None:
    playback = FakePlayback()
    speaker = CutOffSpeaker(playback)
    frames = stream(
        WAKE,
        noise(500),
        tone(1000),
        noise(1500),
        WAKE,  # interrupts the reply
        noise(500),
        tone(1000),
        noise(1500),
    )
    stt = FakeSTT()
    session, statuses = make(frames, speaker=speaker, transcriber=stt)
    turns = session.run(max_turns=2)
    assert len(turns) == 2 and turns[0].interrupted
    assert statuses.count("waiting") == 1  # the second turn skipped the wait


def conversation(*after_first: bytes):
    return stream(WAKE, noise(500), tone(1000), noise(1500), *after_first)


def test_a_follow_up_needs_no_wake_word() -> None:
    frames = conversation(noise(300), tone(1000), noise(1500))
    session, statuses = make(frames, follow_up_seconds=6.0)
    turns = session.run(max_turns=2)
    assert len(turns) == 2 and all(t.heard for t in turns)
    assert statuses.count("waiting") == 1 and "follow-up" in statuses


def test_silence_after_an_answer_goes_back_to_waiting() -> None:
    frames = conversation(noise(7000), WAKE, noise(500), tone(1000), noise(1500))
    session, statuses = make(frames, follow_up_seconds=2.0)
    turns = session.run(max_turns=2)
    assert len(turns) == 2 and not any(t.timed_out for t in turns)
    assert statuses.count("waiting") == 2  # waited again after the quiet window


def test_follow_up_is_off_by_default() -> None:
    frames = conversation(noise(300), tone(1000), noise(1500))
    session, statuses = make(frames)
    session.run(max_turns=2)
    assert "follow-up" not in statuses


def test_thanks_ends_the_conversation_without_asking_the_model() -> None:
    asked: list[str] = []
    session, statuses = make(
        conversation(noise(300), tone(1000), noise(1500)),
        transcriber=SequenceSTT(["what time is it", "Thanks!"]),
        handler=lambda t: asked.append(t) or "ten o'clock",
        follow_up_seconds=6.0,
    )
    turns = session.run(max_turns=3)
    assert asked == ["what time is it"]
    assert turns[-1].dismissed and not turns[-1].reply
    assert statuses[-1] == "waiting"  # no follow-up window after "thanks"


class SequenceSTT:
    def __init__(self, texts: list[str]) -> None:
        self.texts = list(texts)

    def transcribe(self, pcm: bytes) -> str:
        return self.texts.pop(0) if self.texts else ""


def test_dismissals_are_matched_loosely_but_not_inside_requests() -> None:
    from dumbledore.voice.session import is_dismissal

    assert is_dismissal("Thank you.") and is_dismissal("That’s all!")
    assert not is_dismissal("stop the tests from running") and not is_dismissal("")
