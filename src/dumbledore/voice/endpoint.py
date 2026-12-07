from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

from dumbledore.voice.audio import SILENCE_DB, frame_ms, rms_db


class Phase(str, Enum):
    WAITING = "waiting"  # no speech yet
    SPEAKING = "speaking"
    DONE = "done"


class Outcome(str, Enum):
    SPEECH = "speech"
    NO_SPEECH = "no_speech"
    TOO_LONG = "too_long"


@dataclass
class Endpointer:
    """Decides where an utterance starts and ends, using loudness only.

    The noise floor is learned from the first frames, so a noisy room needs
    a louder voice than a quiet one but no manual tuning.
    """

    silence_ms: int = 900
    max_seconds: float = 20.0
    no_speech_seconds: float = 6.0
    margin_db: float = 12.0
    min_speech_ms: int = 160
    calibrate_frames: int = 4
    min_threshold_db: float = -45.0
    max_threshold_db: float = -25.0
    pre_roll_frames: int = 3
    phase: Phase = Phase.WAITING
    outcome: Outcome | None = None
    _floor_samples: list[float] = field(default_factory=list)
    _pre_roll: list[bytes] = field(default_factory=list)
    _audio: list[bytes] = field(default_factory=list)
    _speech_run_ms: float = 0.0
    _quiet_ms: float = 0.0
    _elapsed_ms: float = 0.0

    @property
    def threshold_db(self) -> float:
        if not self._floor_samples:
            return self.min_threshold_db
        floor = sorted(self._floor_samples)[len(self._floor_samples) // 2]
        # Clamped, so a loud first word can never make the room look too noisy to hear.
        return min(
            self.max_threshold_db, max(self.min_threshold_db, floor + self.margin_db)
        )

    def audio(self) -> bytes:
        return b"".join(self._audio)

    def feed(self, frame: bytes) -> bool:
        """Add one frame. Returns True once the utterance is finished."""
        if self.phase == Phase.DONE:
            return True
        step = frame_ms(len(frame) // 2)
        self._elapsed_ms += step
        level = rms_db(frame)

        if (
            len(self._floor_samples) < self.calibrate_frames
            and level <= self.max_threshold_db
        ):
            # Treat the first quiet frames as background noise.
            self._floor_samples.append(level)
            self._remember(frame)
            return self._check_limits()

        loud = level > self.threshold_db
        if self.phase == Phase.WAITING:
            self._remember(frame)
            self._speech_run_ms = self._speech_run_ms + step if loud else 0.0
            if self._speech_run_ms >= self.min_speech_ms:
                self.phase = Phase.SPEAKING
                self._audio = list(self._pre_roll)
                self._quiet_ms = 0.0
        else:
            self._audio.append(frame)
            self._quiet_ms = 0.0 if loud else self._quiet_ms + step
            if self._quiet_ms >= self.silence_ms:
                return self._finish(Outcome.SPEECH)
        return self._check_limits()

    def _remember(self, frame: bytes) -> None:
        self._pre_roll.append(frame)
        del self._pre_roll[: -self.pre_roll_frames]

    def _check_limits(self) -> bool:
        if (
            self.phase == Phase.WAITING
            and self._elapsed_ms >= self.no_speech_seconds * 1000
        ):
            return self._finish(Outcome.NO_SPEECH)
        if self._elapsed_ms >= self.max_seconds * 1000:
            outcome = (
                Outcome.TOO_LONG if self.phase == Phase.SPEAKING else Outcome.NO_SPEECH
            )
            return self._finish(outcome)
        return False

    def _finish(self, outcome: Outcome) -> bool:
        self.phase = Phase.DONE
        self.outcome = outcome
        return True


def record_utterance(
    frames,
    *,
    silence_ms: int = 900,
    max_seconds: float = 20.0,
    no_speech_seconds: float = 6.0,
    on_speech: Callable[[], None] | None = None,
) -> tuple[bytes, Outcome]:
    """Consume frames until one utterance is complete. `on_speech` is called once, as
    soon as speech is heard to start."""
    ep = Endpointer(
        silence_ms=silence_ms,
        max_seconds=max_seconds,
        no_speech_seconds=no_speech_seconds,
    )
    announced = False
    for frame in frames:
        if ep.feed(frame):
            break
        if on_speech is not None and not announced and ep.phase == Phase.SPEAKING:
            announced = True
            on_speech()
    else:
        # The source ended: keep whatever speech we have.
        if ep.phase == Phase.SPEAKING:
            return ep.audio(), Outcome.SPEECH
        return b"", Outcome.NO_SPEECH
    audio = ep.audio() if ep.outcome != Outcome.NO_SPEECH else b""
    return audio, ep.outcome or Outcome.NO_SPEECH


__all__ = ["SILENCE_DB", "Endpointer", "Outcome", "Phase", "record_utterance"]
