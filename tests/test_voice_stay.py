from __future__ import annotations

from pathlib import Path

import pytest
from audio_fixtures import noise, tone
from test_voice_name_orb import SayThis
from test_voice_session import WAKE, FakeSpeaker, make, stream

from dumbledore.voice.audio import split_frames
from dumbledore.voice.namewake import (
    calibrate,
    find_name,
    load_aliases,
    save_aliases,
    skeleton,
)
from dumbledore.voice.session import is_dismissal


@pytest.mark.parametrize(
    "said",
    [
        "thanks",
        "Thank you.",
        "okay thank you very much",
        "that's all",
        "I'm all good",
        "go away",
        "Dumbledore, go away",
        "no that's it, thanks",
        "never mind",
        "goodbye",
        "that will be all, thank you",
        "stop",
    ],
)
def test_closing_sentences_end_the_conversation(said: str) -> None:
    assert is_dismissal(said)


@pytest.mark.parametrize(
    "said",
    [
        "",
        "thanks, open the browser",
        "stop the tests from running",
        "what is all this",
        "go to my downloads folder",
        "close the browser window and then show me the log",
        "i'm good at chess, who made the best opening",
    ],
)
def test_requests_are_not_mistaken_for_goodbyes(said: str) -> None:
    assert not is_dismissal(said)


def test_skeleton_keeps_the_consonants() -> None:
    assert skeleton("dumbledore") == "dmbldr"
    assert skeleton("Dumberdoo") == "dmbrd"
    assert skeleton("ph") == "f"


@pytest.mark.parametrize(
    "said",
    [
        "Dumberdoo.",
        "double door.",
        "dumber door.",
        "dhamba doh",
        "Dumbo do open the browser",
    ],
)
def test_the_ways_a_voice_gets_the_name_misheard_still_wake_it(said: str) -> None:
    assert find_name(said, "dumbledore")[0]


@pytest.mark.parametrize(
    "said",
    [
        "come back to work",
        "I'm glad to go",
        "that might go with it",
        "d",
        "number three",
    ],
)
def test_unrelated_speech_still_does_not_wake_it(said: str) -> None:
    assert not find_name(said, "dumbledore")[0]


def test_a_spelling_learned_from_the_owner_is_accepted() -> None:
    assert not find_name("Dhammedo open it", "dumbledore")[0]
    assert find_name("Dhammedo open it", "dumbledore", frozenset({"dhammedo"})) == (
        True,
        "open it",
    )


def test_calibration_remembers_how_the_voice_is_written_down(tmp_path: Path) -> None:
    said: list[str] = []
    speech = noise(400) + tone(1200) + noise(1500)
    frames = iter(list(split_frames(speech)) * 5)
    stt = SayThis(
        "Dhammedo", "Dumberdoo.", "Dhammedo", "thank you", "something else", ""
    )
    found = calibrate(frames, stt, rounds=5, say=said.append)
    assert found == {
        "dhammedo",
        "dumberdoo",
    }  # words that do not start like the name are dropped
    save_aliases(tmp_path, found)
    assert load_aliases(tmp_path) == frozenset({"dhammedo", "dumberdoo"})


def test_missing_or_damaged_alias_file_means_no_aliases(tmp_path: Path) -> None:
    assert load_aliases(tmp_path) == frozenset()
    (tmp_path / "wake_aliases.json").write_text("{nope")
    assert load_aliases(tmp_path) == frozenset()


def two_turns():
    return stream(
        WAKE, noise(500), tone(1000), noise(1500), noise(300), tone(1000), noise(1500)
    )


def test_it_stays_on_until_told_to_go_away() -> None:
    from test_voice_session import SequenceSTT

    session, statuses = make(
        stream(
            WAKE,
            noise(500),
            tone(1000),
            noise(1500),
            noise(9000),  # a long quiet spell: it keeps waiting
            tone(1000),
            noise(1500),
            noise(300),
            tone(1000),
            noise(1500),
        ),
        transcriber=SequenceSTT(["what time is it", "open the browser", "thank you"]),
        follow_up_seconds=2.0,
        stay_active=True,
    )
    turns = session.run()
    assert [t.heard for t in turns] == [
        "what time is it",
        "open the browser",
        "thank you",
    ]
    assert turns[-1].dismissed and not session.active
    assert "waiting" not in statuses[1:-1]  # never went back to waiting for the name
    assert statuses[-1] == "waiting"  # until dismissed


def test_a_goodbye_is_spoken() -> None:
    from test_voice_session import FakeSTT

    speaker = FakeSpeaker()
    session, _ = make(
        stream(WAKE, noise(500), tone(1000), noise(1500)),
        transcriber=FakeSTT("go away"),
        speaker=speaker,
    )
    turn = session.run_once()
    assert turn is not None and turn.dismissed and speaker.said == ["Goodbye."]


def test_a_stranger_does_not_end_the_owners_session() -> None:
    from test_voice_session import SequenceSTT

    answers = iter([False, True, True])
    session, _ = make(
        stream(
            WAKE,
            noise(500),
            tone(1000),
            noise(1500),
            noise(300),
            tone(1000),
            noise(1500),
            noise(300),
            tone(1000),
            noise(1500),
        ),
        transcriber=SequenceSTT(["open it", "what time is it", "thanks"]),
        verifier=lambda a: next(answers),
        follow_up_seconds=2.0,
        stay_active=True,
    )
    turns = session.run()
    assert [t.denied for t in turns] == [True, False, False]
    assert turns[-1].dismissed


def test_a_long_silence_can_end_the_session_when_a_timeout_is_set(monkeypatch) -> None:
    import dumbledore.voice.session as sess

    clock = iter(range(0, 10_000, 100))
    monkeypatch.setattr(sess.time, "monotonic", lambda: float(next(clock)))
    session, _ = make(
        stream(WAKE, noise(500), tone(1000), noise(1500), noise(9000)),
        follow_up_seconds=2.0,
        stay_active=True,
        session_timeout_minutes=1.0,
    )
    session.run(max_turns=1)  # one request, then the quiet spell runs the clock out
    assert not session.active  # the quiet spell ended the session


def test_the_orb_is_told_when_you_start_speaking() -> None:
    session, statuses = make(stream(WAKE, noise(500), tone(1000), noise(1500)))
    session.run_once()
    assert statuses.index("hearing") < statuses.index("thinking")
