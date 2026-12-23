from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from audio_fixtures import noise, tone
from test_voice_session import FakeSTT, make

from dumbledore.config import Settings
from dumbledore.voice import orb
from dumbledore.voice.audio import split_frames
from dumbledore.voice.namewake import NameDetector, find_name


@pytest.mark.parametrize(
    ("said", "after"),
    [
        ("Dumbledore", ""),
        ("Dumbledore, what time is it?", "what time is it?"),
        ("hey dumbledore open the browser", "open the browser"),
        ("Dumbledor what's the weather", "what's the weather"),
        ("dumble door list the files", "list the files"),
        ("Dumbledore.", ""),
        ("Dumberdoo.", ""),
        ("double door.", ""),
        ("dhamba doh", ""),
    ],
)
def test_the_name_is_found_however_it_is_spelled(said: str, after: str) -> None:
    assert find_name(said, "dumbledore") == (True, after)


@pytest.mark.parametrize(
    "said",
    [
        "",
        "what time is it",
        "I was reading about the headmaster and then later Dumbledore came up",
        "the bumblebee flew by",
    ],
)
def test_other_speech_does_not_wake_it(said: str) -> None:
    assert find_name(said, "dumbledore")[0] is False


class SayThis:
    def __init__(self, *texts: str) -> None:
        self.texts = list(texts)
        self.calls = 0

    def transcribe(self, pcm: bytes) -> str:
        self.calls += 1
        return self.texts.pop(0) if self.texts else ""


def feed_all(detector: NameDetector, pcm: bytes) -> list[bool]:
    return [detector.process(f) for f in split_frames(pcm)]


def test_the_detector_only_listens_when_someone_speaks() -> None:
    stt = SayThis("dumbledore what time is it")
    det = NameDetector(stt)
    assert not any(feed_all(det, noise(3000)))
    assert stt.calls == 0  # silence is never turned into text
    assert any(feed_all(det, noise(400) + tone(1200) + noise(1500)))
    assert det.carry == "what time is it"


def test_speech_without_the_name_is_dropped() -> None:
    det = NameDetector(SayThis("so anyway I told him it was fine"))
    assert not any(feed_all(det, noise(400) + tone(1200) + noise(1500)))
    assert det.carry == ""


def test_reset_clears_what_was_carried() -> None:
    det = NameDetector(SayThis("dumbledore open the browser"))
    feed_all(det, noise(400) + tone(1200) + noise(1500))
    assert det.carry
    det.reset()
    assert det.carry == ""


def test_a_request_said_with_the_name_needs_no_second_recording() -> None:
    stt = FakeSTT("dumbledore what time is it please")
    det = NameDetector(SayThis("dumbledore what time is it"))
    frames = iter(
        list(split_frames(noise(400) + tone(1200) + noise(1500)))
        + list(split_frames(noise(9000)))
    )
    session, statuses = make(frames, detector=det, transcriber=stt)
    turn = session.run_once()
    # The main model re-reads the same phrase (one transcription, no new recording),
    # and its reading of the words after the name is the one used.
    assert turn is not None and turn.heard == "what time is it please"
    assert len(stt.heard) == 1
    assert statuses == ["waiting", "thinking"]


def test_the_first_reading_is_kept_when_the_better_one_lost_the_name() -> None:
    stt = FakeSTT("the time is it")
    det = NameDetector(SayThis("dumbledore what time is it"))
    frames = iter(
        list(split_frames(noise(400) + tone(1200) + noise(1500)))
        + list(split_frames(noise(9000)))
    )
    session, _ = make(frames, detector=det, transcriber=stt)
    turn = session.run_once()
    assert turn is not None and turn.heard == "what time is it"


def test_request_in_finds_the_words_after_the_name() -> None:
    det = NameDetector(SayThis(""))
    assert (
        det.request_in("Dumbledore, open the Brave browser.")
        == "open the Brave browser"
    )
    assert det.request_in("open the browser") is None


def test_the_name_alone_then_the_request_still_works() -> None:
    stt = FakeSTT("what time is it")
    det = NameDetector(SayThis("Dumbledore."))
    frames = iter(
        list(split_frames(noise(400) + tone(1200) + noise(1500)))
        + list(split_frames(noise(500) + tone(1000) + noise(1500)))
    )
    session, _ = make(frames, detector=det, transcriber=stt)
    turn = session.run_once()
    assert turn is not None and turn.heard == "what time is it" and stt.heard


def test_orb_states(tmp_path: Path) -> None:
    target = tmp_path / "run" / "orb.state"
    for status, word in [
        ("waiting", "idle"),
        ("listening", "ready"),
        ("follow-up", "ready"),
        ("hearing", "hearing"),
        ("thinking", "thinking"),
        ("speaking", "speaking"),
        ("heard nothing", "idle"),
    ]:
        orb.publish(status, target)
        assert target.read_text() == word + "\n"
    assert (target.parent.stat().st_mode & 0o777) == 0o700


def test_orb_publish_never_raises(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    orb.publish("listening", blocker / "inside" / "orb.state")  # cannot be created


def test_orb_state_path_prefers_the_private_runtime_folder(monkeypatch) -> None:
    monkeypatch.delenv("DUMBLEDORE_ORB_STATE", raising=False)
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")
    assert orb.state_path() == Path("/run/user/1000/dumbledore/orb.state")
    monkeypatch.setenv("DUMBLEDORE_ORB_STATE", "/tmp/x.state")
    assert orb.state_path() == Path("/tmp/x.state")


def test_settings_for_the_name_and_orb() -> None:
    s = Settings()
    assert s.wake_mode == "word" and s.wake_name == "dumbledore" and s.orb is True
    assert Settings(wake_mode="name").wake_mode == "name"
    with pytest.raises(ValueError):
        Settings(wake_mode="shout")


def test_install_writes_both_units_and_only_starts_the_listener_when_asked(
    tmp_path: Path,
) -> None:
    from dumbledore.cli import install_user_units

    calls: list[list[str]] = []

    def runner(cmd, **_kw):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stderr="")

    assert (
        install_user_units(
            "/bin/dumbledore", start_voice=False, unit_dir=tmp_path, runner=runner
        )
        == []
    )
    voice = (tmp_path / "dumbledore-voice.service").read_text()
    assert "ExecStart=/bin/dumbledore voice listen" in voice
    assert (
        "ExecStart=/bin/dumbledore orb"
        in (tmp_path / "dumbledore-orb.service").read_text()
    )
    assert ["systemctl", "--user", "start", "dumbledore-orb"] in calls
    assert ["systemctl", "--user", "start", "dumbledore-voice"] not in calls

    calls.clear()
    install_user_units(
        "/bin/dumbledore", start_voice=True, unit_dir=tmp_path, runner=runner
    )
    assert ["systemctl", "--user", "start", "dumbledore-voice"] in calls


def test_install_reports_a_failed_step(tmp_path: Path) -> None:
    from dumbledore.cli import install_user_units

    def runner(cmd, **_kw):
        return SimpleNamespace(returncode=1, stderr="no bus")

    problems = install_user_units(
        "x", start_voice=False, unit_dir=tmp_path, runner=runner
    )
    assert problems and "no bus" in problems[0]


def test_orb_file_ships_with_the_package() -> None:
    from importlib import resources

    text = (resources.files("dumbledore.orb") / "orb.qml").read_text(encoding="utf-8")
    assert "dumbledore-orb" in text and "Quickshell" in text


def test_the_orb_knows_every_state_the_session_can_publish() -> None:
    from importlib import resources

    text = (resources.files("dumbledore.orb") / "orb.qml").read_text(encoding="utf-8")
    for word in set(orb.ORB_STATES.values()):
        assert f'"{word}"' in text, word


def test_with_one_shared_model_the_request_is_not_heard_twice() -> None:
    stt = FakeSTT("should not be used")
    det = NameDetector(SayThis("dumbledore what time is it"), final=True)
    frames = iter(
        list(split_frames(noise(400) + tone(1200) + noise(1500)))
        + list(split_frames(noise(9000)))
    )
    session, _ = make(frames, detector=det, transcriber=stt)
    turn = session.run_once()
    assert turn is not None and turn.heard == "what time is it"
    assert stt.heard == []  # the name listener's reading was already the final one


class Main:
    model_name = "base.en"

    def __init__(self) -> None:
        self.calls: list[bool | None] = []
        self.warmed = 0

    def warm(self) -> None:
        self.warmed += 1

    def transcribe(self, pcm: bytes, *, vad: bool | None = None) -> str:
        self.calls.append(vad)
        return "dumbledore hi"


def test_the_name_listener_shares_the_main_model() -> None:
    from dumbledore import cli
    from dumbledore.voice.stt import PhraseTranscriber

    main = Main()
    det = cli._make_detector(Settings(wake_mode="name"), main)
    assert det.final and isinstance(det.transcriber, PhraseTranscriber)
    assert det.transcriber.main is main
    det.transcriber.transcribe(b"\0" * 32000)
    assert main.calls == [False]  # phrases are already cut out: no second VAD pass
    det.transcriber.warm()
    assert main.warmed == 1


def test_a_different_name_model_still_hears_again() -> None:
    from dumbledore import cli
    from dumbledore.voice.stt import WhisperTranscriber

    settings = Settings(wake_mode="name", name_wake_model="tiny.en")
    det = cli._make_detector(settings, Main())
    assert not det.final and isinstance(det.transcriber, WhisperTranscriber)
    assert det.transcriber.model_name == "tiny.en"
    assert Settings(name_wake_model="").name_listener_model == "base.en"


def test_phrase_transcriber_works_with_a_plain_transcriber() -> None:
    from dumbledore.voice.stt import PhraseTranscriber

    plain = SayThis("hello")
    assert PhraseTranscriber(plain).transcribe(b"x") == "hello"


def test_the_state_file_exists_before_the_orb_starts(tmp_path: Path) -> None:
    target = tmp_path / "run" / "orb.state"
    orb.ensure_state_file(target)
    assert target.read_text() == "idle\n"
    orb.publish("thinking", target)
    orb.ensure_state_file(target)  # an existing state is left alone
    assert target.read_text() == "thinking\n"


def test_the_orb_retries_a_missing_state_file() -> None:
    from importlib import resources

    qml = (resources.files("dumbledore.orb") / "orb.qml").read_text()
    assert "running: stateFile.missing" in qml and "stateFile.reload()" in qml
