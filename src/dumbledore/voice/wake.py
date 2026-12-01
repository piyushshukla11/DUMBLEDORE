from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, Protocol

from dumbledore.voice.audio import FRAME_SAMPLES, AudioError, frame_ms

# Ready-made words that ship with openWakeWord. There is no model for
# "Dumbledore" yet; a custom one is planned for the ml-models milestone.
KNOWN_WORDS = ("hey_jarvis", "alexa", "hey_mycroft", "hey_marvin", "timer", "weather")


class WakeDetector(Protocol):
    def process(self, frame: bytes) -> bool: ...

    def reset(self) -> None: ...


class ScoreGate:
    """Turns a stream of scores into single wake events."""

    def __init__(self, threshold: float = 0.5, cooldown_ms: float = 2000.0) -> None:
        self.threshold = threshold
        self.cooldown_ms = cooldown_ms
        self._cool = 0.0

    def update(self, score: float, step_ms: float = frame_ms()) -> bool:
        if self._cool > 0:
            self._cool -= step_ms
            return False
        if score >= self.threshold:
            self._cool = self.cooldown_ms
            return True
        return False

    def reset(self) -> None:
        self._cool = 0.0


def check_word(word: str) -> str:
    if word not in KNOWN_WORDS:
        raise AudioError(
            f"Unknown wake word {word!r}. Choose one of: {', '.join(KNOWN_WORDS)}"
        )
    return word


class OpenWakeWordDetector:
    """Listens for a wake word with openWakeWord. Everything stays local."""

    def __init__(self, word: str = "hey_jarvis", threshold: float = 0.5) -> None:
        self.word = check_word(word)
        self._gate = ScoreGate(threshold)
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            import openwakeword
            from openwakeword.model import Model
        except ImportError as exc:
            raise AudioError(
                'Voice needs extra packages: pip install "dumbledore[voice]"'
            ) from exc
        try:
            try:
                self._model = Model(
                    wakeword_models=[self.word], inference_framework="onnx"
                )
            except TypeError:
                # Older releases take file paths and ship the models inside the package.
                path = openwakeword.models[self.word]["model_path"]
                self._model = Model(wakeword_model_paths=[path])
        except Exception as exc:
            raise AudioError(
                f"Could not load the wake word model {self.word!r}: {exc}. "
                "Run `dumbledore voice setup`."
            ) from exc
        return self._model

    def process(self, frame: bytes) -> bool:
        import numpy as np

        model = self._load()
        samples = np.frombuffer(frame[: FRAME_SAMPLES * 2], dtype=np.int16)
        scores = model.predict(samples)
        score = max(
            (float(v) for k, v in scores.items() if str(k).startswith(self.word)),
            default=0.0,
        )
        return self._gate.update(score)

    def reset(self) -> None:
        self._gate.reset()
        if self._model is not None and hasattr(self._model, "reset"):
            self._model.reset()


def download_wake_models() -> str:
    """Fetch wake word models where the installed version needs them."""
    try:
        import openwakeword
    except ImportError as exc:
        raise AudioError(
            'Voice needs extra packages: pip install "dumbledore[voice]"'
        ) from exc
    fetch = getattr(getattr(openwakeword, "utils", None), "download_models", None)
    if fetch is None:
        return "This openWakeWord version already ships its models."
    try:
        fetch()
    except Exception as exc:
        raise AudioError(f"Could not download wake word models: {exc}") from exc
    return "Wake word models are ready."


def wait_for_wake(
    frames: Iterable[bytes],
    detector: WakeDetector,
    *,
    is_muted: Callable[[], bool] = lambda: False,
    should_stop: Callable[[], bool] = lambda: False,
) -> bool:
    """Block until the wake word is heard. Muted audio is never analysed."""
    for frame in frames:
        if should_stop():
            return False
        if is_muted():
            continue
        if detector.process(frame):
            return True
    return False
