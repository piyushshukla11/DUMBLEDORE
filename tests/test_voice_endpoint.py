from __future__ import annotations

from audio_fixtures import noise, silence, tone

from dumbledore.voice.audio import FRAME_BYTES, split_frames
from dumbledore.voice.endpoint import Endpointer, Outcome, Phase, record_utterance


def run(pcm: bytes, **kw) -> tuple[bytes, Outcome]:
    return record_utterance(split_frames(pcm), **kw)


def test_detects_a_spoken_phrase_between_silences() -> None:
    pcm = noise(400) + tone(1200) + noise(1500)
    audio, outcome = run(pcm)
    assert outcome == Outcome.SPEECH
    assert 1200 * 32 <= len(audio) <= (1200 + 1200) * 32  # includes trailing pause


def test_ends_after_trailing_silence_not_before() -> None:
    short_gap = noise(400) + tone(500) + noise(300) + tone(500) + noise(1500)
    audio, outcome = run(short_gap, silence_ms=900)
    assert outcome == Outcome.SPEECH
    assert len(audio) >= 1300 * 32  # the 300 ms pause did not cut the phrase off


def test_pure_silence_is_no_speech() -> None:
    audio, outcome = run(noise(8000), no_speech_seconds=2)
    assert outcome == Outcome.NO_SPEECH and audio == b""


def test_stops_when_speech_runs_too_long() -> None:
    audio, outcome = run(noise(400) + tone(10_000), max_seconds=3)
    assert outcome == Outcome.TOO_LONG and audio


def test_short_click_is_not_speech() -> None:
    pcm = noise(400) + tone(40) + noise(8000)
    _, outcome = run(pcm, no_speech_seconds=3)
    assert outcome == Outcome.NO_SPEECH


def test_noisy_room_raises_the_threshold() -> None:
    quiet, loud = Endpointer(), Endpointer()
    for f in split_frames(noise(500, 50)):
        quiet.feed(f)
    for f in split_frames(noise(500, 3000)):
        loud.feed(f)
    assert loud.threshold_db > quiet.threshold_db + 10


def test_speech_in_a_noisy_room() -> None:
    pcm = noise(500, 1000) + tone(1000, 12000) + noise(1500, 1000)
    _, outcome = run(pcm)
    assert outcome == Outcome.SPEECH


def test_pre_roll_keeps_the_first_syllable() -> None:
    ep = Endpointer()
    for f in split_frames(noise(400) + tone(800) + noise(1200)):
        if ep.feed(f):
            break
    assert ep.audio()[: FRAME_BYTES * 3] != b"\x00" * (FRAME_BYTES * 3)
    assert len(ep.audio()) > 800 * 32


def test_source_ending_mid_speech_keeps_audio() -> None:
    audio, outcome = run(noise(400) + tone(600))
    assert outcome == Outcome.SPEECH and len(audio) > 0


def test_empty_source() -> None:
    assert run(b"") == (b"", Outcome.NO_SPEECH)


def test_done_endpointer_ignores_more_frames() -> None:
    ep = Endpointer(no_speech_seconds=0.2)
    for f in split_frames(silence(500)):
        ep.feed(f)
    assert ep.phase == Phase.DONE and ep.feed(b"\x01" * FRAME_BYTES) is True


def test_speaking_right_away_still_works() -> None:
    # nobody leaves a pause for calibration after the wake word
    audio, outcome = run(tone(900) + noise(1500))
    assert outcome == Outcome.SPEECH and len(audio) >= 900 * 32


def test_threshold_is_clamped() -> None:
    loud = Endpointer()
    for f in split_frames(noise(500, 12000)):
        loud.feed(f)
    assert loud.threshold_db <= -25.0
