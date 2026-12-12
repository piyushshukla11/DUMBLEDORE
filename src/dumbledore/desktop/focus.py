"""What the user is pointing at: the text they highlighted, or the words under the cursor.

Both are much faster than a screenshot for a vision model. Measured on this laptop:
reading the highlighted text takes under 10 ms, and reading the words in a box around
the cursor (one small screenshot and tesseract on one thread) about 1.1 s, against
about 7 s for the vision model to describe the whole screen.

The highlighted text on Linux (the "primary selection") stays set until something else is
highlighted, so a selection from an hour ago would still be there. A SelectionClock,
started with the voice assistant, notes when the selection last changed, so "this" means
the highlight only if it is recent; otherwise the words under the cursor are read.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from dumbledore.desktop.capture import CaptureError, Region, capture_screen

MAX_TEXT = 4000
RECENT_SECONDS = 120.0
# The box read around the cursor: wide, since text runs sideways.
BOX_W, BOX_H = 900, 260
_TIMEOUT = 3.0


@dataclass(frozen=True)
class Focus:
    text: str
    source: str  # "selection" or "cursor"


def selection_command(
    env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> list[str] | None:
    """The program that prints the highlighted text in this session, if any."""
    env = os.environ if env is None else env
    if env.get("WAYLAND_DISPLAY") and which("wl-paste"):
        return ["wl-paste", "--primary", "--no-newline", "--type", "text"]
    if env.get("DISPLAY"):
        if which("xclip"):
            return ["xclip", "-o", "-selection", "primary"]
        if which("xsel"):
            return ["xsel", "--primary", "--output"]
    return None


def cursor_command(
    env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> list[str] | None:
    env = os.environ if env is None else env
    if env.get("HYPRLAND_INSTANCE_SIGNATURE") and which("hyprctl"):
        return ["hyprctl", "cursorpos"]
    if env.get("DISPLAY") and which("xdotool"):
        return ["xdotool", "getmouselocation", "--shell"]
    return None


def parse_cursor(output: str) -> tuple[int, int] | None:
    """ "681, 797" from hyprctl, or "X=681\\nY=797\\n..." from xdotool."""
    text = output.strip()
    try:
        if "X=" in text:
            pairs = dict(
                line.split("=", 1) for line in text.splitlines() if "=" in line
            )
            return int(pairs["X"]), int(pairs["Y"])
        x, y = (int(float(part)) for part in text.split(","))
        return x, y
    except (KeyError, ValueError):
        return None


def box_around(x: int, y: int, w: int = BOX_W, h: int = BOX_H) -> Region:
    """A box centred on the cursor, kept on the screen's top and left edges."""
    return Region(max(0, x - w // 2), max(0, y - h // 2), w, h)


def clean_text(text: str) -> str:
    """Tidy OCR or selection text: no blank-line runs, no control characters, capped."""
    kept = "".join(ch for ch in text if ch in "\n\t" or ch.isprintable())
    lines = [" ".join(line.split()) for line in kept.splitlines()]
    out: list[str] = []
    for line in lines:
        if line or (out and out[-1]):
            out.append(line)
    return "\n".join(out).strip()[:MAX_TEXT]


async def _output(cmd: list[str], env: Mapping[str, str] | None = None) -> str | None:
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            stdin=asyncio.subprocess.DEVNULL,
            start_new_session=True,
            env=dict(env) if env is not None else None,
        )
    except OSError:
        return None
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=_TIMEOUT)
    except TimeoutError:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await proc.wait()
        return None
    if proc.returncode != 0:
        return None
    return out.decode("utf-8", errors="replace")


async def read_selection() -> str:
    cmd = selection_command()
    if cmd is None:
        return ""
    return clean_text(await _output(cmd) or "")


async def read_near_cursor(captures_dir: Path) -> str:
    """The words in a box around the mouse pointer, read with tesseract."""
    if not shutil.which("tesseract"):
        raise CaptureError("Install tesseract to read the text under the cursor.")
    cmd = cursor_command()
    where = parse_cursor(await _output(cmd) or "") if cmd else None
    if where is None:
        raise CaptureError("Could not find the mouse pointer in this session.")
    image = await capture_screen(captures_dir, region=box_around(*where))
    try:
        # One thread is faster here: tesseract's threads cost more than they save on
        # a small image (1.1 s against 2.0 s on this laptop).
        env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
        text = await _output(["tesseract", str(image), "-", "--psm", "6"], env)
    finally:
        image.unlink(missing_ok=True)
    return clean_text(text or "")


class SelectionClock:
    """Notes when the highlighted text last changed, from wl-paste --watch.

    Without it (X11, or the clock not started) any highlighted text counts as recent.
    """

    def __init__(self, recent: float = RECENT_SECONDS) -> None:
        self._recent = recent
        self._changed: float | None = None
        self._proc: subprocess.Popen[bytes] | None = None

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> bool:
        if not (os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-paste")):
            return False
        try:
            self._proc = subprocess.Popen(
                ["wl-paste", "--primary", "--watch", "echo", "changed"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
            )
        except OSError:
            return False
        threading.Thread(target=self._follow, daemon=True).start()
        return True

    def _follow(self) -> None:
        proc = self._proc
        assert proc is not None and proc.stdout is not None
        first = True
        for _line in proc.stdout:
            if first:
                first = False  # wl-paste reports what was already there on start
                continue
            self._changed = time.monotonic()

    def note_change(self) -> None:
        self._changed = time.monotonic()

    def is_recent(self) -> bool:
        if not self.running:
            return True
        return (
            self._changed is not None
            and time.monotonic() - self._changed <= self._recent
        )

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
        self._proc = None


CLOCK = SelectionClock()


async def read_focus(captures_dir: Path, allow_cursor: bool = True) -> Focus | None:
    """The recent highlighted text, else the words under the cursor, else None."""
    if CLOCK.is_recent():
        chosen = await read_selection()
        if chosen:
            return Focus(chosen, "selection")
    if not allow_cursor:
        return None
    words = await read_near_cursor(captures_dir)
    return Focus(words, "cursor") if words else None
