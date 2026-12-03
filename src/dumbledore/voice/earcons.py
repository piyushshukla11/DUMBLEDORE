"""Short sounds instead of a screen: a rising chime when it hears you, a low tone on a problem.

The tones are made here (no audio files are shipped) and played with whatever player the system
has. If there is none, or no sound device, it stays silent: sounds are a nicety, never a need.
"""

from __future__ import annotations

import io
import math
import shutil
import struct
import subprocess
import wave
from collections.abc import Callable
from pathlib import Path

RATE = 22050
# name -> [(frequency Hz, milliseconds), ...]
SOUNDS: dict[str, list[tuple[float, int]]] = {
    "wake": [(660.0, 70), (880.0, 100)],
    "done": [(880.0, 60), (660.0, 90)],
    "error": [(240.0, 180)],
}
_PLAYERS = ("pw-play", "paplay", "aplay")


def tone_wav(notes: list[tuple[float, int]], volume: float = 0.25) -> bytes:
    """A mono 16-bit WAV of sine notes with short fades so they do not click."""
    frames = bytearray()
    for freq, ms in notes:
        count = int(RATE * ms / 1000)
        fade = max(1, int(RATE * 0.008))
        for i in range(count):
            envelope = min(1.0, i / fade, (count - i) / fade)
            sample = math.sin(2 * math.pi * freq * i / RATE) * volume * envelope
            frames += struct.pack("<h", int(sample * 32767))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(bytes(frames))
    return buffer.getvalue()


def sound_file(name: str, folder: Path) -> Path:
    """The WAV for `name`, written once into `folder`."""
    path = folder / f"{name}.wav"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        path.write_bytes(tone_wav(SOUNDS[name]))
    return path


def play(
    name: str,
    folder: Path,
    *,
    which: Callable[[str], str | None] = shutil.which,
    start: Callable[..., object] = subprocess.Popen,
) -> bool:
    """Start the sound and return at once. False if there is nothing to play it with."""
    if name not in SOUNDS:
        return False
    player = next((found for p in _PLAYERS if (found := which(p))), None)
    if player is None:
        return False
    try:
        start(
            [player, str(sound_file(name, folder))],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return False
    return True
