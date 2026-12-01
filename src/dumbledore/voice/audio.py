from __future__ import annotations

import array
import math
import sys
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Self

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 1_280  # 80 ms, the chunk size openWakeWord expects
FRAME_BYTES = FRAME_SAMPLES * 2
MAX_WAV_BYTES = 40_000_000
SILENCE_DB = -100.0


class AudioError(Exception):
    pass


def frame_ms(samples: int = FRAME_SAMPLES) -> float:
    return samples * 1000 / SAMPLE_RATE


def to_samples(pcm: bytes) -> array.array:
    samples = array.array("h")
    samples.frombytes(pcm[: len(pcm) - (len(pcm) % 2)])
    if sys.byteorder == "big":
        samples.byteswap()
    return samples


def rms_db(pcm: bytes) -> float:
    """Loudness of 16-bit PCM in dB relative to full scale (silence = -100)."""
    samples = to_samples(pcm)
    if not samples:
        return SILENCE_DB
    mean_square = sum(s * s for s in samples) / len(samples)
    if mean_square <= 0:
        return SILENCE_DB
    return max(SILENCE_DB, 20 * math.log10(math.sqrt(mean_square) / 32768))


def read_wav(path: Path) -> bytes:
    """Read a 16 kHz, mono, 16-bit WAV file into raw PCM bytes."""
    path = Path(path)
    if not path.is_file():
        raise AudioError(f"No such file: {path}")
    if path.stat().st_size > MAX_WAV_BYTES:
        raise AudioError("That audio file is too large (limit is about 20 minutes)")
    try:
        with wave.open(str(path), "rb") as wav:
            channels, width, rate = (
                wav.getnchannels(),
                wav.getsampwidth(),
                wav.getframerate(),
            )
            if (channels, width, rate) != (1, 2, SAMPLE_RATE):
                raise AudioError(
                    f"Need 16 kHz mono 16-bit audio, got {rate} Hz, "
                    f"{channels} channel(s), {width * 8}-bit. Convert with: "
                    "ffmpeg -i in.wav -ar 16000 -ac 1 -sample_fmt s16 out.wav"
                )
            return wav.readframes(wav.getnframes())
    except (wave.Error, EOFError) as exc:
        raise AudioError(f"Not a readable WAV file: {exc}") from exc


def write_wav(path: Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm)


def split_frames(pcm: bytes) -> Iterator[bytes]:
    """Cut PCM into fixed frames; the last one is padded with silence."""
    for start in range(0, len(pcm), FRAME_BYTES):
        chunk = pcm[start : start + FRAME_BYTES]
        yield chunk + b"\x00" * (FRAME_BYTES - len(chunk))


class MicSource:
    """Live microphone frames. Needs the optional `voice` extra."""

    def __init__(self, device: int | str | None = None) -> None:
        self._device = device
        self._stream: Any = None

    def __enter__(self) -> Self:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise AudioError(
                'Voice needs extra packages: pip install "dumbledore[voice]"'
            ) from exc
        try:
            self._stream = sd.RawInputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="int16",
                blocksize=FRAME_SAMPLES,
                device=self._device,
            )
            self._stream.start()
        except Exception as exc:  # sounddevice raises several error types
            raise AudioError(f"Could not open the microphone: {exc}") from exc
        return self

    def __exit__(self, *_: object) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def frames(self) -> Iterator[bytes]:
        if self._stream is None:
            raise AudioError("The microphone is not open")
        while True:
            data, _overflow = self._stream.read(FRAME_SAMPLES)
            yield bytes(data)


def list_input_devices() -> list[str]:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise AudioError(
            'Voice needs extra packages: pip install "dumbledore[voice]"'
        ) from exc
    return [
        f"{i}: {d['name']}"
        for i, d in enumerate(sd.query_devices())
        if d.get("max_input_channels", 0) > 0
    ]
