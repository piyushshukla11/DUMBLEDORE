from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from dumbledore.reminders.notify import send_notification
from dumbledore.safety.redaction import redact_secrets
from dumbledore.voice.audio import AudioError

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


class Playback:
    """Speech that is playing right now and can be cut off."""

    def __init__(
        self, process: subprocess.Popen | None, cleanup: Path | None = None
    ) -> None:
        self._process = process
        self._cleanup = cleanup

    def done(self) -> bool:
        return self._process is None or self._process.poll() is not None

    def stop(self) -> None:
        proc = self._process
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        self._release()

    def wait(self) -> bool:
        """Block until the speech ends. True if it played to the end."""
        ok = self._process is None or self._process.wait() == 0
        self._release()
        return ok

    def _release(self) -> None:
        if self._cleanup is not None:
            self._cleanup.unlink(missing_ok=True)
            self._cleanup = None


def _play(
    cmd: list[str], opener: Callable[..., subprocess.Popen]
) -> subprocess.Popen | None:
    try:
        return opener(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return None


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
    def __init__(
        self,
        exe: str,
        runner: Runner = subprocess.run,
        opener: Callable[..., subprocess.Popen] = subprocess.Popen,
    ) -> None:
        self._exe = exe
        self._runner = runner
        self._opener = opener

    def start(self, text: str) -> Playback | None:
        clean = speakable(text)
        if not clean:
            return None
        process = _play([self._exe, "--", clean], self._opener)
        return Playback(process) if process is not None else None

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
        opener: Callable[..., subprocess.Popen] = subprocess.Popen,
    ) -> None:
        self._model = Path(model)
        self._piper = piper
        self._player = next((p for p in _PLAYERS if which(p)), None)
        self._runner = runner
        self._opener = opener

    def _synthesize(self, clean: str) -> Path | None:
        fd, name = tempfile.mkstemp(suffix=".wav", prefix="dumbledore-tts-")
        os.close(fd)
        wav = Path(name)
        made = _run(
            [self._piper, "--model", str(self._model), "--output_file", str(wav)],
            self._runner,
            input=clean.encode("utf-8"),
        )
        if not made:
            wav.unlink(missing_ok=True)
            return None
        return wav

    def start(self, text: str) -> Playback | None:
        clean = speakable(text)
        if not clean or self._player is None:
            return None
        wav = self._synthesize(clean)
        if wav is None:
            return None
        process = _play([self._player, str(wav)], self._opener)
        if process is None:
            wav.unlink(missing_ok=True)
            return None
        return Playback(process, cleanup=wav)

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


# A calm British voice, fetched only by `dumbledore voice setup`.
DEFAULT_VOICE = "en_GB-alan-medium"
VOICES_FOLDER = "voices"


def find_piper(which: Callable[[str], str | None] = shutil.which) -> str | None:
    """Piper on the PATH, or beside this Python (where `pipx inject` puts it)."""
    found = which("piper")
    if found:
        return found
    beside = Path(sys.executable).with_name("piper")
    return str(beside) if which(str(beside)) else None


def downloaded_voice(data_dir: Path) -> Path | None:
    return next(iter(sorted((Path(data_dir) / VOICES_FOLDER).glob("*.onnx"))), None)


def download_voice(
    data_dir: Path, name: str = DEFAULT_VOICE, runner: Runner = subprocess.run
) -> Path:
    """Fetch a Piper voice. Only runs on explicit request."""
    folder = Path(data_dir) / VOICES_FOLDER
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    command = [sys.executable, "-m", "piper.download_voices", name]
    done = runner([*command, "--download-dir", str(folder)], check=False)
    target = folder / f"{name}.onnx"
    if done.returncode != 0 or not target.is_file():
        raise AudioError(f"Could not download the voice {name!r}.")
    return target


def choose_speaker(
    piper_model: Path | None = None,
    which: Callable[[str], str | None] = shutil.which,
    runner: Runner = subprocess.run,
    data_dir: Path | None = None,
) -> tuple[Speaker, str]:
    if piper_model is None and data_dir is not None:
        piper_model = downloaded_voice(data_dir)
    piper = find_piper(which)
    if piper and piper_model is not None and Path(piper_model).is_file():
        speaker = PiperSpeaker(piper_model, piper, which=which, runner=runner)
        return speaker, "piper"
    for exe in ("espeak-ng", "espeak"):
        if which(exe):
            return EspeakSpeaker(exe, runner), exe
    return NotifySpeaker(), "notification"
