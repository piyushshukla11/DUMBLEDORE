"""Synthetic audio for the voice tests (no real recordings needed)."""

from __future__ import annotations

import array
import math
import random

from dumbledore.voice.audio import SAMPLE_RATE


def tone(ms: int, amplitude: int = 8000, hz: int = 440) -> bytes:
    n = SAMPLE_RATE * ms // 1000
    return array.array(
        "h",
        (
            int(amplitude * math.sin(2 * math.pi * hz * i / SAMPLE_RATE))
            for i in range(n)
        ),
    ).tobytes()


def silence(ms: int) -> bytes:
    return b"\x00\x00" * (SAMPLE_RATE * ms // 1000)


def noise(ms: int, amplitude: int = 100, seed: int = 1) -> bytes:
    rng = random.Random(seed)
    n = SAMPLE_RATE * ms // 1000
    return array.array(
        "h", (rng.randint(-amplitude, amplitude) for _ in range(n))
    ).tobytes()
