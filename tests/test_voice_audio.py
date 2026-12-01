from __future__ import annotations

import array
import math
from pathlib import Path

import pytest

from dumbledore.voice import audio
from dumbledore.voice.audio import (
    FRAME_BYTES,
    SAMPLE_RATE,
    AudioError,
    MicSource,
    read_wav,
    rms_db,
    split_frames,
    write_wav,
)


def tone(ms: int, amplitude: int = 8000, hz: int = 440) -> bytes:
    n = SAMPLE_RATE * ms // 1000
    samples = array.array(
        "h",
        (
            int(amplitude * math.sin(2 * math.pi * hz * i / SAMPLE_RATE))
            for i in range(n)
        ),
    )
    return samples.tobytes()


def test_rms_db_levels() -> None:
    assert rms_db(b"") == -100.0
    assert rms_db(b"\x00" * 100) == -100.0
    loud = rms_db(tone(100, 20000))
    quiet = rms_db(tone(100, 200))
    assert -10 < loud < 0 and quiet < loud - 30


def test_wav_roundtrip(tmp_path: Path) -> None:
    pcm = tone(250)
    write_wav(tmp_path / "a.wav", pcm)
    assert read_wav(tmp_path / "a.wav") == pcm


def test_read_wav_rejects_wrong_format(tmp_path: Path) -> None:
    import wave

    bad = tmp_path / "stereo.wav"
    with wave.open(str(bad), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(b"\x00" * 400)
    with pytest.raises(AudioError, match="16 kHz mono"):
        read_wav(bad)


def test_read_wav_errors(tmp_path: Path, monkeypatch) -> None:
    with pytest.raises(AudioError, match="No such file"):
        read_wav(tmp_path / "missing.wav")
    junk = tmp_path / "junk.wav"
    junk.write_bytes(b"not a wav at all")
    with pytest.raises(AudioError, match="readable"):
        read_wav(junk)
    big = tmp_path / "big.wav"
    write_wav(big, tone(100))
    monkeypatch.setattr(audio, "MAX_WAV_BYTES", 10)
    with pytest.raises(AudioError, match="too large"):
        read_wav(big)


def test_split_frames_pads_last() -> None:
    frames = list(split_frames(b"\x01\x00" * 1500))
    assert len(frames) == 2 and all(len(f) == FRAME_BYTES for f in frames)
    assert frames[1][-2:] == b"\x00\x00"
    assert list(split_frames(b"")) == []


def test_mic_needs_open_stream_and_extra(monkeypatch) -> None:
    mic = MicSource()
    with pytest.raises(AudioError, match="not open"):
        next(mic.frames())
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "sounddevice":
            raise ImportError("no module")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(AudioError, match=r"dumbledore\[voice\]"), MicSource():
        pass
