from __future__ import annotations

from pathlib import Path

import pytest
from audio_fixtures import noise, tone
from test_voice_name_orb import SayThis
from test_voice_session import WAKE, FakeSpeaker, FakeSTT, make, stream

from dumbledore.voice import orb
from dumbledore.voice import speaker as spk
from dumbledore.voice.audio import SAMPLE_RATE, AudioError, split_frames
from dumbledore.voice.namewake import NameDetector


def pcm(seconds_long: float) -> bytes:
    return b"\x01\x00" * int(SAMPLE_RATE * seconds_long)


class FakeEmbedder:
    """Maps a recording to a fixed direction by its first byte."""

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, audio: bytes) -> list[float]:
        self.calls += 1
        return [1.0, 0.0] if audio[:1] == b"\x01" else [0.0, 1.0]


def gate(threshold: float = 0.55) -> spk.VoiceGate:
    return spk.VoiceGate(FakeEmbedder(), spk.Voiceprint([1.0, 0.0], 5), threshold)


def test_cosine_and_average() -> None:
    assert spk.cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert spk.cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert spk.cosine([0, 0], [1, 1]) == 0.0
    # direction counts, not loudness
    assert spk.average([[2.0, 0.0], [0.0, 0.5]]) == pytest.approx([0.5, 0.5])


def test_the_owner_is_let_in_and_others_are_not() -> None:
    g = gate()
    assert g.verify(pcm(1.5)) is True and g.last_score == pytest.approx(1.0)
    other = b"\x02\x00" * SAMPLE_RATE * 2
    assert g.verify(other) is False and g.last_score == pytest.approx(0.0)


def test_speech_that_is_too_short_to_judge_is_not_accepted() -> None:
    embedder = FakeEmbedder()
    g = spk.VoiceGate(embedder, spk.Voiceprint([1.0, 0.0], 5))
    assert g.verify(pcm(0.3)) is False
    assert embedder.calls == 0


def test_voiceprint_is_saved_privately_and_can_be_forgotten(tmp_path: Path) -> None:
    path = spk.Voiceprint([0.1, 0.2, 0.3], 5).save(tmp_path)
    assert (path.stat().st_mode & 0o777) == 0o600
    loaded = spk.Voiceprint.load(tmp_path)
    assert loaded is not None and loaded.centroid == [0.1, 0.2, 0.3]
    assert loaded.samples == 5
    assert spk.forget(tmp_path) is True and spk.Voiceprint.load(tmp_path) is None
    assert spk.forget(tmp_path) is False


def test_a_damaged_or_foreign_voiceprint_is_ignored(tmp_path: Path) -> None:
    spk.voiceprint_path(tmp_path).write_text("not json")
    assert spk.Voiceprint.load(tmp_path) is None
    spk.voiceprint_path(tmp_path).write_text(
        '{"model": "some_other.onnx", "centroid": [1.0]}'
    )
    assert spk.Voiceprint.load(tmp_path) is None


def test_model_download_is_checked_against_the_pinned_hash(tmp_path: Path) -> None:
    with pytest.raises(AudioError, match="checksum"):
        spk.download_model(tmp_path, fetch=lambda url: b"tampered")
    assert not spk.model_path(tmp_path).exists()


def test_model_download_keeps_a_good_file_and_does_not_fetch_twice(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(spk, "MODEL_SHA256", spk._sha256(b"model bytes"))
    seen: list[str] = []

    def fetch(url: str) -> bytes:
        seen.append(url)
        return b"model bytes"

    path = spk.download_model(tmp_path, fetch=fetch)
    assert path.read_bytes() == b"model bytes" and seen == [spk.MODEL_URL]
    spk.download_model(tmp_path, fetch=fetch)
    assert len(seen) == 1


def test_enrolling_builds_a_voiceprint_from_the_prompts() -> None:
    said: list[str] = []
    one = [1.0, 0.0]

    class Embedder:
        def embed(self, audio: bytes) -> list[float]:
            return one

    speech = noise(400) + tone(2200) + noise(1500)
    frames = iter(list(split_frames(speech)) * 3)
    prompts = ("one", "two", "three")
    voiceprint, scores = spk.enroll(
        frames, Embedder(), prompts=prompts, say=said.append
    )
    assert voiceprint.samples == 3 and voiceprint.centroid == pytest.approx(one)
    assert scores == pytest.approx([1.0, 1.0, 1.0])
    assert any("Say: one" in line for line in said)


def test_enrolling_gives_up_when_nothing_is_heard() -> None:
    with pytest.raises(AudioError, match="enough of your voice"):
        spk.enroll(
            iter(split_frames(noise(40000))), FakeEmbedder(), prompts=("x",), tries=1
        )


def lock_session(frames, verifier, **kw):
    return make(frames, verifier=verifier, **kw)


def test_a_stranger_hears_access_denied_and_nothing_runs() -> None:
    asked: list[str] = []
    speaker = FakeSpeaker()
    frames = stream(WAKE, noise(500), tone(1000), noise(1500))
    session, statuses = lock_session(
        frames,
        lambda audio: False,
        speaker=speaker,
        handler=lambda t: asked.append(t) or "ran",
    )
    turn = session.run_once()
    assert turn is not None and turn.denied and turn.reply == "Access denied."
    assert asked == [] and speaker.said == ["Access denied."]
    assert turn.heard == ""  # what a stranger said is not kept
    assert "denied" in statuses and "speaking" not in statuses


def test_the_owner_goes_straight_through() -> None:
    heard_audio: list[bytes] = []

    def verifier(audio: bytes) -> bool:
        heard_audio.append(audio)
        return True

    frames = stream(WAKE, noise(500), tone(1000), noise(1500))
    session, _ = lock_session(frames, verifier)
    turn = session.run_once()
    assert turn is not None and not turn.denied and turn.reply
    assert heard_audio and len(heard_audio[0]) > 0  # the request itself was checked


def test_no_follow_up_window_opens_after_a_denial() -> None:
    frames = stream(
        WAKE, noise(500), tone(1000), noise(1500), noise(300), tone(1000), noise(1500)
    )
    session, statuses = lock_session(frames, lambda a: False, follow_up_seconds=6.0)
    session.run(max_turns=2)
    assert "follow-up" not in statuses


def test_goodbye_does_not_need_the_right_voice() -> None:
    session, _ = lock_session(
        stream(WAKE, noise(500), tone(1000), noise(1500)),
        lambda a: False,
        transcriber=FakeSTT("thanks"),
    )
    turn = session.run_once()
    assert turn is not None and turn.dismissed and not turn.denied


def test_the_voice_of_a_name_and_request_in_one_breath_is_checked() -> None:
    checked: list[int] = []
    det = NameDetector(SayThis("dumbledore what time is it"))
    frames = iter(
        list(split_frames(noise(400) + tone(1200) + noise(1500)))
        + list(split_frames(noise(9000)))
    )
    session, _ = make(
        frames, detector=det, verifier=lambda a: checked.append(len(a)) or False
    )
    turn = session.run_once()
    assert turn is not None and turn.denied and checked and checked[0] > 16000


def test_denied_orb_state(tmp_path: Path) -> None:
    orb.publish("denied", tmp_path / "s")
    assert (tmp_path / "s").read_text() == "denied\n"


def test_lock_settings() -> None:
    from dumbledore.config import Settings

    s = Settings()
    assert s.voice_lock is True and s.voice_match_threshold == 0.70
    with pytest.raises(ValueError):
        Settings(voice_match_threshold=0.05)


def test_forget_command(tmp_path: Path, monkeypatch) -> None:
    from typer.testing import CliRunner

    from dumbledore.cli import app

    monkeypatch.setenv("DUMBLEDORE_DATA_DIR", str(tmp_path))
    spk.Voiceprint([1.0], 1).save(tmp_path)
    result = CliRunner().invoke(app, ["voice", "forget"])
    assert result.exit_code == 0 and "deleted" in result.output
    assert spk.Voiceprint.load(tmp_path) is None


def test_listening_refuses_to_start_unlocked_when_the_model_is_missing(
    tmp_path: Path, monkeypatch
) -> None:
    import typer
    from rich.console import Console

    from dumbledore import cli
    from dumbledore.config import Settings

    spk.Voiceprint([1.0], 1).save(tmp_path)
    settings = Settings(data_dir=tmp_path)
    with pytest.raises(typer.Exit):
        cli._voice_gate(settings, Console())
    assert (
        cli._voice_gate(Settings(data_dir=tmp_path, voice_lock=False), Console())
        is None
    )
    assert cli._voice_gate(Settings(data_dir=tmp_path / "none"), Console()) is None


# ---------------------------------------------------------------- 0.73: prints per mic, scores, short follow-ups


def test_an_old_one_print_file_still_loads(tmp_path: Path) -> None:
    import json

    spk.voiceprint_path(tmp_path).write_text(
        json.dumps(
            {
                "model": spk.MODEL_FILE,
                "samples": 5,
                "created": "x",
                "centroid": [1.0, 0.0],
            }
        )
    )
    prints = spk.Voiceprints.load(tmp_path)
    assert prints is not None and len(prints.prints) == 1
    assert prints.prints[0].centroid == [1.0, 0.0] and prints.samples == 5


def test_a_voice_matches_its_closest_print_and_prints_are_kept_per_label(
    tmp_path: Path,
) -> None:
    laptop = spk.Voiceprint([1.0, 0.0], 5, label="laptop")
    ears = spk.Voiceprint([0.0, 1.0], 5, label="earphones", genuine=[0.8, 0.7])
    spk.Voiceprints([laptop]).with_print(ears).save(tmp_path)
    prints = spk.Voiceprints.load(tmp_path)
    assert prints is not None and [p.label for p in prints.prints] == [
        "laptop",
        "earphones",
    ]
    assert prints.prints[1].genuine == [0.8, 0.7]
    assert prints.best([0.1, 0.9])[1] == "earphones"
    # enrolling the same microphone again replaces its print, not the others
    again = prints.with_print(spk.Voiceprint([0.6, 0.8], 5, label="earphones"))
    assert [p.centroid for p in again.prints] == [[1.0, 0.0], [0.6, 0.8]]


def test_saving_one_print_replaces_them_all(tmp_path: Path) -> None:
    spk.Voiceprints(
        [
            spk.Voiceprint([1.0, 0.0], 5, label="a"),
            spk.Voiceprint([0.0, 1.0], 5, label="b"),
        ]
    ).save(tmp_path)
    spk.Voiceprint([0.5, 0.5], 5).save(tmp_path)
    prints = spk.Voiceprints.load(tmp_path)
    assert prints is not None and len(prints.prints) == 1


def test_the_gate_uses_every_print_and_explains_itself() -> None:
    prints = spk.Voiceprints(
        [
            spk.Voiceprint([0.0, 1.0], 5, label="laptop"),
            spk.Voiceprint([1.0, 0.0], 5, label="ears"),
        ]
    )
    g = spk.VoiceGate(FakeEmbedder(), prints, 0.7)
    assert g.verify(pcm(1.5)) is True
    assert g.explain() == "voice check: match, 1.00 (needs 0.70, closest print: ears)"
    assert g.verify(pcm(0.3)) is False and "too short" in g.explain()
    g2 = spk.VoiceGate(FakeEmbedder(), spk.Voiceprint([0.6, 0.8], 5), 0.7)
    assert g2.verify(pcm(1.5)) is False
    assert g2.explain() == "voice check: no match, 0.60 (needs 0.70)"


def test_leave_one_out_scores_are_lower_than_self_scores() -> None:
    samples = [[1.0, 0.1], [1.0, -0.1], [0.9, 0.4]]
    honest = spk.leave_one_out(samples)
    centroid = spk.average(samples)
    flattering = [spk.cosine(centroid, e) for e in samples]
    assert len(honest) == 3 and all(
        h <= f + 1e-9 for h, f in zip(honest, flattering, strict=True)
    )
    assert spk.leave_one_out([[1.0, 0.0]]) == []


def test_a_suggested_threshold_stays_between_the_floor_and_the_current_one() -> None:
    assert spk.suggest_threshold([0.8, 0.9], 0.7) is None  # all let in already
    assert spk.suggest_threshold([0.62, 0.75, 0.8], 0.7) == 0.57
    assert spk.suggest_threshold([0.2, 0.9], 0.7) == spk.SUGGEST_FLOOR
    assert spk.suggest_threshold([], 0.7) is None


def test_enrolling_keeps_honest_same_voice_scores() -> None:
    frames = stream(
        *(x for _ in range(3) for x in (noise(300), tone(1800), noise(1500)))
    )
    voiceprint, _ = spk.enroll(
        frames, FakeEmbedder(), prompts=("a", "b", "c"), say=lambda t: None
    )
    assert len(voiceprint.genuine) == 3


def _first_only():
    calls = {"n": 0}

    def verifier(audio: bytes) -> bool:
        calls["n"] += 1
        return (
            calls["n"] == 1
        )  # the first request is the owner; later ones cannot be judged

    return verifier


def test_a_short_follow_up_in_a_verified_conversation_is_let_in(monkeypatch) -> None:
    from dumbledore.voice import session as voice_session

    monkeypatch.setattr(
        voice_session, "MIN_SECONDS", 30.0
    )  # every recording counts as short
    asked: list[str] = []
    frames = stream(
        WAKE, noise(500), tone(1000), noise(1500), noise(300), tone(500), noise(1500)
    )
    session, statuses = lock_session(
        frames,
        _first_only(),
        follow_up_seconds=6.0,
        handler=lambda t: asked.append(t) or "ok",
    )
    session.run(max_turns=2)
    assert len(asked) == 2 and "denied" not in statuses


def test_a_short_request_that_starts_a_conversation_is_still_refused(
    monkeypatch,
) -> None:
    from dumbledore.voice import session as voice_session

    monkeypatch.setattr(voice_session, "MIN_SECONDS", 30.0)
    session, _ = lock_session(
        stream(WAKE, noise(500), tone(500), noise(1500)), lambda a: False
    )
    turn = session.run_once()
    assert turn is not None and turn.denied


def test_the_short_follow_up_trust_runs_out(monkeypatch) -> None:
    from dumbledore.voice import session as voice_session

    monkeypatch.setattr(voice_session, "MIN_SECONDS", 30.0)
    monkeypatch.setattr(voice_session, "TRUST_SHORT_SECONDS", -1.0)
    asked: list[str] = []
    frames = stream(
        WAKE, noise(500), tone(1000), noise(1500), noise(300), tone(500), noise(1500)
    )
    session, statuses = lock_session(
        frames,
        _first_only(),
        follow_up_seconds=6.0,
        handler=lambda t: asked.append(t) or "ok",
    )
    session.run(max_turns=2)
    assert len(asked) == 1 and "denied" in statuses


def test_a_long_follow_up_from_someone_else_is_still_refused(monkeypatch) -> None:
    asked: list[str] = []
    frames = stream(
        WAKE, noise(500), tone(1000), noise(1500), noise(300), tone(1500), noise(1500)
    )
    session, statuses = lock_session(
        frames,
        _first_only(),
        follow_up_seconds=6.0,
        handler=lambda t: asked.append(t) or "ok",
    )
    session.run(max_turns=2)
    assert len(asked) == 1 and "denied" in statuses


def test_each_voice_check_is_logged_with_its_score(capsys) -> None:
    from rich.console import Console

    from dumbledore.cli import _logged_check

    check = _logged_check(gate(0.7), Console())
    assert check(pcm(1.5)) is True
    assert "voice check: match, 1.00 (needs 0.70)" in capsys.readouterr().out
