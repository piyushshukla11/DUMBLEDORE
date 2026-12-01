from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from dumbledore.reminders.notify import send_notification
from dumbledore.safety.redaction import redact_secrets

MAX_SPOKEN_CHARS = 600
SPEAK_TIMEOUT = 60.0

_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_URL_RE = re.compile(r"https?://\S+")
_MARKUP_RE = re.compile(r"[`*_#>|]+")
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_PLAYERS = ("pw-play", "paplay", "aplay")

Runner = Callable[..., subprocess.CompletedProcess]


class Speaker(Protocol):
    def speak(self, text: str) -> bool: ...


def speakable(text: str) -> str:
    """Make a reply fit for reading aloud: no code, links, markup or secrets."""
    text = _CODE_BLOCK_RE.sub(" (code omitted) ", text)
    text = _URL_RE.sub(" link ", text)
    text = _MARKUP_RE.sub(" ", _CONTROL_RE.sub(" ", _ANSI_RE.sub(" ", text)))
    text = re.sub(r"\s+", " ", redact_secrets(text)).strip()
    if len(text) > MAX_SPOKEN_CHARS:
        text = text[:MAX_SPOKEN_CHARS].rsplit(" ", 1)[0] + "..."
    return text


def _run(cmd: list[str], runner: Runner, **kw: object) -> bool:
    try:
        done = runner(
            cmd, capture_output=True, timeout=SPEAK_TIMEOUT, check=False, **kw
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


class EspeakSpeaker:
    def __init__(self, exe: str, runner: Runner = subprocess.run) -> None:
        self._exe = exe
        self._runner = runner

    def speak(self, text: str) -> bool:
        clean = speakable(text)
        # "--" keeps text that starts with a dash from being read as an option.
        return bool(clean) and _run([self._exe, "--", clean], self._runner)


class PiperSpeaker:
    def __init__(
        self,
        model: Path,
        piper: str = "piper",
        which: Callable[[str], str | None] = shutil.which,
        runner: Runner = subprocess.run,
    ) -> None:
        self._model = Path(model)
        self._piper = piper
        self._player = next((p for p in _PLAYERS if which(p)), None)
        self._runner = runner

    def speak(self, text: str) -> bool:
        clean = speakable(text)
        if not clean or self._player is None:
            return False
        fd, name = tempfile.mkstemp(suffix=".wav", prefix="dumbledore-tts-")
        os.close(fd)
        wav = Path(name)
        try:
            made = _run(
                [self._piper, "--model", str(self._model), "--output_file", str(wav)],
                self._runner,
                input=clean.encode("utf-8"),
            )
            return made and _run([self._player, str(wav)], self._runner)
        finally:
            wav.unlink(missing_ok=True)


class NotifySpeaker:
    """Last resort when no voice engine is installed: show the reply instead."""

    def __init__(self, notify: Callable[[str, str], bool] = send_notification) -> None:
        self._notify = notify

    def speak(self, text: str) -> bool:
        clean = speakable(text)
        return bool(clean) and self._notify("Dumbledore", clean)


def choose_speaker(
    piper_model: Path | None = None,
    which: Callable[[str], str | None] = shutil.which,
    runner: Runner = subprocess.run,
) -> tuple[Speaker, str]:
    if piper_model is not None and which("piper") and Path(piper_model).is_file():
        return PiperSpeaker(piper_model, which=which, runner=runner), "piper"
    for exe in ("espeak-ng", "espeak"):
        if which(exe):
            return EspeakSpeaker(exe, runner), exe
    return NotifySpeaker(), "notification"
