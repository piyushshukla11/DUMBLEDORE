from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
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
    """What identifies a voice on one microphone: a list of numbers. The recordings are
    never kept. `genuine` holds how well each enrolment sample matched the others (each
    one left out of the average in turn): your real scores, used to suggest a threshold."""

    centroid: list[float]
    samples: int
    model: str = MODEL_FILE
    created: str = ""
    label: str = ""
    genuine: list[float] = field(default_factory=list)

    def score(self, embedding: list[float]) -> float:
        return cosine(self.centroid, embedding)

    def _body(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "samples": self.samples,
            "created": self.created or datetime.now(UTC).isoformat(timespec="seconds"),
            "centroid": self.centroid,
            "genuine": self.genuine,
        }

    def save(self, data_dir: Path) -> Path:
        """Replace any enrolled voice with this one."""
        return Voiceprints([self]).save(data_dir)

    @classmethod
    def load(cls, data_dir: Path) -> Voiceprint | None:
        """The first enrolled print (see Voiceprints for all of them)."""
        prints = Voiceprints.load(data_dir)
        return prints.prints[0] if prints else None


@dataclass
class Voiceprints:
    """Every enrolled print of the owner's voice, one per microphone (`voice enroll --add`).
    A voice matches when it is close to any of them: a Bluetooth headset in call mode
    sounds very different from the laptop's own microphone."""

    prints: list[Voiceprint]
    model: str = MODEL_FILE

    @property
    def samples(self) -> int:
        return sum(p.samples for p in self.prints)

    def best(self, embedding: list[float]) -> tuple[float, str]:
        """The closest print's score and label."""
        scored = [(p.score(embedding), p.label) for p in self.prints]
        return max(scored, key=lambda s: s[0]) if scored else (0.0, "")

    def score(self, embedding: list[float]) -> float:
        return self.best(embedding)[0]

    def with_print(self, extra: Voiceprint) -> Voiceprints:
        """These prints plus another; one with the same label is replaced."""
        kept = [p for p in self.prints if not extra.label or p.label != extra.label]
        return Voiceprints([*kept, extra], self.model)

    def save(self, data_dir: Path) -> Path:
        path = voiceprint_path(data_dir)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        body = {"model": self.model, "prints": [p._body() for p in self.prints]}
        scratch = path.with_suffix(".tmp")
        fd = os.open(scratch, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(body, handle)
        scratch.replace(path)
        return path

    @classmethod
    def load(cls, data_dir: Path) -> Voiceprints | None:
        """The enrolled prints, or None. Reads the older one-print file too."""
        try:
            body = json.loads(voiceprint_path(data_dir).read_text(encoding="utf-8"))
            if body.get("model") != MODEL_FILE:
                return None  # made with another model: it would not compare
            raw = body.get("prints", [body])
            prints = []
            for item in raw:
                centroid = [float(x) for x in item["centroid"]]
                if not centroid:
                    return None
                prints.append(
                    Voiceprint(
                        centroid,
                        int(item.get("samples", 0)),
                        body["model"],
                        item.get("created", ""),
                        str(item.get("label", "") or ""),
                        [float(x) for x in item.get("genuine", []) or []],
                    )
                )
            return cls(prints, body["model"]) if prints else None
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


def leave_one_out(embeddings: list[list[float]]) -> list[float]:
    """How well each sample matches the average of the others: honest same-voice scores
    (a sample compared with an average that includes itself always looks too good)."""
    if len(embeddings) < 2:
        return []
    return [
        cosine(average(embeddings[:i] + embeddings[i + 1 :]), e)
        for i, e in enumerate(embeddings)
    ]


# A suggested threshold never goes below this. Other people's voices usually score far
# lower with this model, but that was only checked with generated voices (verify).
SUGGEST_FLOOR = 0.45
SUGGEST_MARGIN = 0.05


def suggest_threshold(scores: list[float], current: float) -> float | None:
    """A threshold that would have let in nearly all of these owner scores, or None when
    the current one already does. Never below SUGGEST_FLOOR, never above `current`."""
    if not scores:
        return None
    ordered = sorted(scores)
    low = (
        ordered[max(0, int(len(ordered) * 0.1) - 1)]
        if len(ordered) >= 10
        else ordered[0]
    )
    want = round(max(SUGGEST_FLOOR, low - SUGGEST_MARGIN), 2)
    return want if want < current else None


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
    """Says whether some speech is the enrolled voice, and remembers why (`explain`)."""

    def __init__(
        self,
        embedder: Any,
        voiceprint: Voiceprint | Voiceprints,
        threshold: float = 0.70,
    ) -> None:
        self._embedder = embedder
        self._prints = (
            voiceprint
            if isinstance(voiceprint, Voiceprints)
            else Voiceprints([voiceprint])
        )
        self.threshold = threshold
        self.last_score = 0.0
        self.last_label = ""
        self.last_short = False

    def verify(self, pcm: bytes) -> bool:
        self.last_score, self.last_label = 0.0, ""
        self.last_short = seconds(pcm) < MIN_SECONDS
        if self.last_short:
            return False  # too short to recognise anyone
        self.last_score, self.last_label = self._prints.best(self._embedder.embed(pcm))
        return self.last_score >= self.threshold

    def explain(self) -> str:
        """One line for the log: the score against the threshold (no words, no audio)."""
        if self.last_short:
            return f"voice check: too short to judge (under {MIN_SECONDS:.1f} s)"
        on = f", closest print: {self.last_label}" if self.last_label else ""
        verdict = "match" if self.last_score >= self.threshold else "no match"
        return f"voice check: {verdict}, {self.last_score:.2f} (needs {self.threshold:.2f}{on})"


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
    genuine = [round(x, 4) for x in leave_one_out(embeddings)]
    return Voiceprint(centroid, len(embeddings), genuine=genuine), scores
