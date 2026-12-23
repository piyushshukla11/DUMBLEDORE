"""Watch the screen while the voice assistant runs, so "what just happened" can be answered.

Every few seconds a tiny thumbnail (a twentieth of the screen's size, raw pixels) is
compared with the last one. Only when enough of it changed is a half-size screenshot
taken and described in a sentence by the local vision model; the screenshot is deleted
at once. The descriptions are kept in memory only, for half an hour, and never written
to disk. Nothing is captured while voice is muted, and a tick is skipped while a spoken
request is being answered, so the vision model never slows a reply.
"""

from __future__ import annotations

import asyncio
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dumbledore.desktop.capture import CaptureError, capture_screen, detect_backend
from dumbledore.desktop.vision import describe_image
from dumbledore.llm_errors import LLMError

WATCH_QUESTION = (
    "In one short sentence, say what the user is doing: which app is in front and what "
    "it shows. Name titles and key words you can read."
)
KEEP_SECONDS = 30 * 60
MAX_SEEN = 40
# How different a thumbnail must be to count as a new screen: the share of pixels whose
# colour moved by more than PIXEL_STEP. A clock ticking or a cursor blinking stays under.
CHANGED_SHARE = 0.03
PIXEL_STEP = 24


@dataclass(frozen=True)
class Seen:
    at: float  # time.time()
    text: str


def parse_ppm(data: bytes) -> tuple[int, int, bytes] | None:
    """Width, height and RGB bytes of a binary PPM (what `grim -t ppm` prints)."""
    if not data.startswith(b"P6"):
        return None
    fields: list[bytes] = []
    pos = 2
    while len(fields) < 3:
        while pos < len(data) and data[pos : pos + 1].isspace():
            pos += 1
        if data[pos : pos + 1] == b"#":
            pos = data.find(b"\n", pos) + 1
            if pos == 0:
                return None
            continue
        end = pos
        while end < len(data) and not data[end : end + 1].isspace():
            end += 1
        if end == pos:
            return None
        fields.append(data[pos:end])
        pos = end
    try:
        width, height, top = (int(f) for f in fields)
    except ValueError:
        return None
    pixels = data[pos + 1 :]
    if top != 255 or len(pixels) < width * height * 3:
        return None
    return width, height, pixels[: width * height * 3]


def changed_share(before: bytes, after: bytes) -> float:
    """The share of pixels that changed visibly between two thumbnails of one size."""
    if len(before) != len(after) or not before:
        return 1.0
    moved = 0
    for i in range(0, len(before), 3):
        if (
            abs(before[i] - after[i]) > PIXEL_STEP
            or abs(before[i + 1] - after[i + 1]) > PIXEL_STEP
            or abs(before[i + 2] - after[i + 2]) > PIXEL_STEP
        ):
            moved += 1
    return moved / (len(before) // 3)


def thumbnail() -> bytes | None:
    """Raw pixels of the whole screen at a twentieth of its size, or None."""
    try:
        if detect_backend() != "grim":
            return None  # X11 programs cannot print a scaled image to a pipe
        done = subprocess.run(
            ["grim", "-s", "0.05", "-t", "ppm", "-"],
            capture_output=True,
            timeout=5,
            check=False,
        )
    except (CaptureError, OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    parsed = parse_ppm(done.stdout)
    return parsed[2] if parsed else None


def ago(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return "just now"
    minutes = seconds // 60
    return f"{minutes} minute{'s' if minutes != 1 else ''} ago"


class ScreenWatcher:
    def __init__(
        self,
        llm: Any,
        model: str,
        captures_dir: Path,
        every: float = 20.0,
        *,
        is_muted: Callable[[], bool] = lambda: False,
        is_busy: Callable[[], bool] = lambda: False,
        grab: Callable[[], bytes | None] = thumbnail,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._llm = llm
        self._model = model
        self._dir = Path(captures_dir)
        self._every = every
        self._muted = is_muted
        self._busy = is_busy
        self._grab = grab
        self._clock = clock
        self._last: bytes | None = None
        self._seen: deque[Seen] = deque(maxlen=MAX_SEEN)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            self._seen.clear()

    @property
    def running(self) -> bool:
        return self._thread is not None and not self._stop.is_set()

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        try:
            while not self._stop.wait(self._every):
                loop.run_until_complete(self.tick())
        finally:
            loop.close()

    async def tick(self) -> bool:
        """Look once. True if a new description was added."""
        if self._muted():
            self._last = None
            return False
        if self._busy():
            return False
        small = self._grab()
        if small is None:
            return False
        if self._last is not None and changed_share(self._last, small) < CHANGED_SHARE:
            return False
        try:
            image = await capture_screen(self._dir, scale=0.5)
        except CaptureError:
            return False
        try:
            text = await describe_image(
                self._llm, image, WATCH_QUESTION, model=self._model
            )
        except (LLMError, OSError):
            return False
        finally:
            image.unlink(missing_ok=True)
        self._last = small
        text = " ".join(text.split())[:400]
        if not text:
            return False
        with self._lock:
            if self._seen and self._seen[-1].text == text:
                return False  # a video playing on: the same note again says nothing
            self._seen.append(Seen(self._clock(), text))
        return True

    def recent(self) -> list[Seen]:
        cutoff = self._clock() - KEEP_SECONDS
        with self._lock:
            while self._seen and self._seen[0].at < cutoff:
                self._seen.popleft()
            return list(self._seen)

    def timeline(self) -> str:
        """What was seen, newest first, as lines for a model to read.

        Newest first, because qwen2.5:3b matched "a minute ago" to the wrong note
        when they ran oldest first (3 of 3 right this way, 2 of 3 the other)."""
        now = self._clock()
        return "\n".join(
            f"- {ago(now - s.at)}: {s.text}" for s in reversed(self.recent())
        )


WATCHER: ScreenWatcher | None = None
