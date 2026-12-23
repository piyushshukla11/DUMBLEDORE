from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Protocol

from dumbledore.extras import missing_packages
from dumbledore.voice.audio import SAMPLE_RATE, AudioError, read_wav

# Whisper tends to invent these when it is fed near-silence.
_HALLUCINATIONS = {
    "thank you",
    "thank you.",
    "thanks for watching",
    "thanks for watching!",
    "you",
    "bye",
    "bye.",
}
_MIN_SAMPLES = SAMPLE_RATE // 4


class Transcriber(Protocol):
    def transcribe(self, pcm: bytes) -> str: ...


def clean_transcript(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if text.lower() in _HALLUCINATIONS:
        return ""
    return text


class WhisperTranscriber:
    """faster-whisper running on this machine. Loaded on first use."""

    def __init__(
        self,
        model: str = "base.en",
        *,
        local_only: bool = True,
        prompt: str | None = None,
        vad: bool = True,
    ) -> None:
        self.model_name = model
        self._prompt = prompt  # a hint for unusual words, such as a name
        self._vad = vad  # off for short phrases that were already cut out by loudness
        self._local_only = local_only
        self._model: Any = None

    def warm(self) -> None:
        """Load the model now, so the first request does not wait for it."""
        self._load()

    def _load(self) -> Any:
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise AudioError(missing_packages("voice")) from exc
            try:
                self._model = WhisperModel(
                    self.model_name,
                    device="cpu",
                    compute_type="int8",
                    local_files_only=self._local_only,
                )
            except Exception as exc:
                hint = (
                    " Run `dumbledore voice setup` to download it."
                    if self._local_only
                    else ""
                )
                raise AudioError(
                    f"Could not load the speech model {self.model_name!r}: {exc}.{hint}"
                ) from exc
        return self._model

    def transcribe(self, pcm: bytes, *, vad: bool | None = None) -> str:
        if len(pcm) // 2 < _MIN_SAMPLES:
            return ""
        import numpy as np

        audio = np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], dtype=np.int16)
        audio = audio.astype(np.float32) / 32768.0
        segments, _info = self._load().transcribe(
            audio,
            beam_size=1,
            vad_filter=self._vad if vad is None else vad,
            condition_on_previous_text=False,
            initial_prompt=self._prompt,
        )
        return clean_transcript(" ".join(seg.text for seg in segments))


class PhraseTranscriber:
    """The main speech model, used for short phrases already cut out by loudness.

    Sharing one loaded model between the name listener and the request means the
    words said with the name are already the final reading: no second pass."""

    def __init__(self, main: Any) -> None:
        self.main = main
        self.model_name = str(getattr(main, "model_name", ""))
        import inspect

        try:
            self._vad_choice = "vad" in inspect.signature(main.transcribe).parameters
        except (TypeError, ValueError):
            self._vad_choice = False

    def warm(self) -> None:
        self.main.warm()

    def transcribe(self, pcm: bytes) -> str:
        if self._vad_choice:
            return self.main.transcribe(pcm, vad=False)
        return self.main.transcribe(pcm)


def transcribe_file(transcriber: Transcriber, path: Path) -> str:
    return transcriber.transcribe(read_wav(path))


def download_whisper_model(name: str) -> str:
    """Fetch a speech model into the local cache. Only runs on explicit request."""
    try:
        from faster_whisper.utils import download_model
    except ImportError as exc:
        raise AudioError(missing_packages("voice")) from exc
    try:
        return str(download_model(name))
    except Exception as exc:
        raise AudioError(f"Could not download {name!r}: {exc}") from exc


def _plain_words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]", " ", text.lower()).split()


def word_errors(reference: str, heard: str) -> tuple[int, int]:
    """(words wrong, words said): substitutions, missing and extra words."""
    said, got = _plain_words(reference), _plain_words(heard)
    row = list(range(len(got) + 1))
    for i, word in enumerate(said, 1):
        prev, row[0] = row[0], i
        for j, other in enumerate(got, 1):
            prev, row[j] = (
                row[j],
                min(row[j] + 1, row[j - 1] + 1, prev + (word != other)),
            )
    return row[-1], len(said)
