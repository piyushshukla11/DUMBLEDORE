from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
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


MAX_MODEL_BYTES = 50_000_000
_MODEL_SUFFIXES = (".onnx", ".tflite")


def check_model_file(path: Path) -> Path:
    """A custom wake word model trained with openWakeWord."""
    path = Path(path).expanduser()
    if path.suffix not in _MODEL_SUFFIXES:
        raise AudioError(
            f"A wake word model must be a .onnx or .tflite file, not {path.name!r}"
        )
    if not path.is_file():
        raise AudioError(f"No wake word model at {path}")
    if path.stat().st_size > MAX_MODEL_BYTES:
        raise AudioError(f"{path.name} is unusually large for a wake word model")
    return path


def model_label(path: Path) -> str:
    """The name openWakeWord reports scores under: the file name without extension."""
    return Path(path).stem


class OpenWakeWordDetector:
    """Listens for a wake word with openWakeWord. Everything stays local.

    Use a ready-made word by name, or pass `model_path` for a word you trained
    yourself (for example "dumbledore" or a pet name).
    """

    def __init__(
        self,
        word: str = "hey_jarvis",
        threshold: float = 0.5,
        model_path: Path | None = None,
    ) -> None:
        self.model_path = check_model_file(model_path) if model_path else None
        self.word = (
            model_label(self.model_path) if self.model_path else check_word(word)
        )
        self._gate = ScoreGate(threshold)
        self._model: Any = None
        self.last_score = 0.0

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
            target = str(self.model_path) if self.model_path else self.word
            framework = (
                "tflite"
                if self.model_path and self.model_path.suffix == ".tflite"
                else "onnx"
            )
            try:
                self._model = Model(
                    wakeword_models=[target], inference_framework=framework
                )
            except TypeError:
                # Older releases take file paths and ship the models inside the package.
                path = (
                    target
                    if self.model_path
                    else openwakeword.models[self.word]["model_path"]
                )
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
        self.last_score = score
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
