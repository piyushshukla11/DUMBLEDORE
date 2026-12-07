from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dumbledore.extras import missing_packages
from dumbledore.voice.audio import SAMPLE_RATE, AudioError
from dumbledore.voice.endpoint import Outcome, record_utterance

# A speaker-recognition model from the sherpa-onnx project (about 26 MB). It is only
# downloaded when you run `dumbledore voice enroll`, and the file is checked against this hash.
MODEL_FILE = "wespeaker_en_voxceleb_resnet34.onnx"
MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    f"speaker-recongition-models/{MODEL_FILE}"
)
MODEL_SHA256 = "5ef208a9da1453335308a6b6f4e6dfbd7e183a38b604de0a57664f45d257fe94"
MODEL_FOLDER = "speaker"
VOICEPRINT_FILE = "voiceprint.json"

# Too little speech makes a voice impossible to judge.
MIN_SECONDS = 0.8
MIN_ENROLL_SECONDS = 1.5
ENROLL_PROMPTS = (
    "The quick brown fox jumps over the lazy dog.",
    "Dumbledore, what is on my calendar for tomorrow morning?",
    "Please open the browser and show me the latest news.",
    "I would like to hear a short summary of my unread messages.",
    "Check the status of this project and tell me what changed.",
)
DENIED_MESSAGE = "Access denied."


def model_path(data_dir: Path) -> Path:
    return Path(data_dir) / MODEL_FOLDER / MODEL_FILE


def voiceprint_path(data_dir: Path) -> Path:
    return Path(data_dir) / VOICEPRINT_FILE


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def seconds(pcm: bytes) -> float:
    return len(pcm) / 2 / SAMPLE_RATE


@dataclass
class Voiceprint:
    """What identifies a voice: a list of numbers. The recordings are never kept."""

    centroid: list[float]
    samples: int
    model: str = MODEL_FILE
    created: str = ""

    def score(self, embedding: list[float]) -> float:
        return cosine(self.centroid, embedding)

    def save(self, data_dir: Path) -> Path:
        path = voiceprint_path(data_dir)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        body = {
            "model": self.model,
            "samples": self.samples,
            "created": self.created or datetime.now(UTC).isoformat(timespec="seconds"),
            "centroid": self.centroid,
        }
        scratch = path.with_suffix(".tmp")
        fd = os.open(scratch, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(body, handle)
        scratch.replace(path)
        return path

    @classmethod
    def load(cls, data_dir: Path) -> Voiceprint | None:
        try:
            body = json.loads(voiceprint_path(data_dir).read_text(encoding="utf-8"))
            centroid = [float(x) for x in body["centroid"]]
            if not centroid or body.get("model") != MODEL_FILE:
                return None  # made with another model: it would not compare
            return cls(
                centroid,
                int(body.get("samples", 0)),
                body["model"],
                body.get("created", ""),
            )
        except (OSError, ValueError, KeyError, TypeError):
            return None


def forget(data_dir: Path) -> bool:
    path = voiceprint_path(data_dir)
    if not path.exists():
        return False
    path.unlink()
    return True


def average(embeddings: list[list[float]]) -> list[float]:
    """The middle of several embeddings, each scaled to length 1 first."""
    normed = []
    for e in embeddings:
        norm = math.sqrt(sum(x * x for x in e)) or 1.0
        normed.append([x / norm for x in e])
    return [sum(col) / len(normed) for col in zip(*normed, strict=True)]


class SherpaEmbedder:
    """Turns speech into a voice embedding, on this machine. Needs the `speaker` extra."""

    def __init__(self, model: Path) -> None:
        self._model = Path(model)
        self._extractor: Any = None

    def load(self) -> Any:
        """Load the model now (and report any problem), instead of on first use."""
        if self._extractor is None:
            try:
                import sherpa_onnx
            except ImportError as exc:
                raise AudioError(missing_packages("speaker")) from exc
            if not self._model.is_file():
                raise AudioError(
                    "The speaker model is missing. Run `dumbledore voice enroll`."
                )
            try:
                config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=str(self._model), num_threads=2
                )
                self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
            except Exception as exc:
                raise AudioError(f"Could not load the speaker model: {exc}") from exc
        return self._extractor

    def embed(self, pcm: bytes) -> list[float]:
        import numpy as np

        extractor = self.load()
        audio = np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], dtype=np.int16)
        stream = extractor.create_stream()
        stream.accept_waveform(SAMPLE_RATE, audio.astype(np.float32) / 32768.0)
        stream.input_finished()
        return [float(x) for x in extractor.compute(stream)]


class VoiceGate:
    """Says whether some speech is the enrolled voice."""

    def __init__(
        self,
        embedder: Any,
        voiceprint: Voiceprint,
        threshold: float = 0.70,
    ) -> None:
        self._embedder = embedder
        self._voiceprint = voiceprint
        self.threshold = threshold
        self.last_score = 0.0

    def verify(self, pcm: bytes) -> bool:
        self.last_score = 0.0
        if seconds(pcm) < MIN_SECONDS:
            return False  # too short to recognise anyone
        self.last_score = self._voiceprint.score(self._embedder.embed(pcm))
        return self.last_score >= self.threshold


def download_model(
    data_dir: Path,
    fetch: Callable[[str], bytes] | None = None,
) -> Path:
    """Fetch the speaker model, check its hash, and keep it. Only on explicit request."""
    target = model_path(data_dir)
    if target.is_file() and _sha256(target.read_bytes()) == MODEL_SHA256:
        return target
    if fetch is None:
        fetch = _http_get
    try:
        data = fetch(MODEL_URL)
    except Exception as exc:
        raise AudioError(f"Could not download the speaker model: {exc}") from exc
    if _sha256(data) != MODEL_SHA256:
        raise AudioError(
            "The downloaded speaker model does not match the expected checksum, so it was discarded."
        )
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    scratch = target.with_suffix(".part")
    scratch.write_bytes(data)
    scratch.replace(target)
    return target


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _http_get(url: str) -> bytes:
    import httpx

    with httpx.Client(follow_redirects=True, timeout=120) as client:
        response = client.get(url)
        response.raise_for_status()
        return response.content


def enroll(
    frames: Iterator[bytes],
    embedder: Any,
    *,
    prompts: tuple[str, ...] = ENROLL_PROMPTS,
    say: Callable[[str], object] = print,
    tries: int = 3,
) -> tuple[Voiceprint, list[float]]:
    """Record the owner reading each prompt, and build a voiceprint from the embeddings.

    Returns the voiceprint and how closely each sample matched the average.
    """
    embeddings: list[list[float]] = []
    for number, prompt in enumerate(prompts, start=1):
        for _ in range(tries):
            say(f"[{number}/{len(prompts)}] Say: {prompt}")
            audio, outcome = record_utterance(
                frames, silence_ms=1100, no_speech_seconds=10
            )
            if outcome != Outcome.SPEECH or seconds(audio) < MIN_ENROLL_SECONDS:
                say("That was too short or quiet. Let's try that one again.")
                continue
            embeddings.append(embedder.embed(audio))
            del audio  # the recording is never kept
            break
        else:
            raise AudioError(
                "Could not record enough of your voice. Try a quieter room."
            )
    centroid = average(embeddings)
    scores = [cosine(centroid, e) for e in embeddings]
    return Voiceprint(centroid, len(embeddings)), scores
