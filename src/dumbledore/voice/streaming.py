from __future__ import annotations

import queue
import threading
from collections.abc import Callable

from dumbledore.voice.tts import Playback

_DONE = object()


class StreamingSpeech:
    """Speaks sentences one after another as they are handed over, and can be cut off.

    `start` is a speaker's way of beginning playback and returning a handle.
    """

    def __init__(
        self,
        start: Callable[[str], Playback | None],
        on_first: Callable[[], None] = lambda: None,
    ) -> None:
        self._start = start
        self._on_first = on_first
        self._queue: queue.Queue[object] = queue.Queue()
        self._lock = threading.Lock()
        self._current: Playback | None = None
        self._cancelled = False
        self.said: list[str] = []
        self.queued = 0
        self._pending = 0  # sentences said but not yet finished playing
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def say(self, sentence: str, *, filler: bool = False) -> None:
        """Queue a sentence. A filler ("one moment") is not part of the answer."""
        if not self._cancelled:
            if not filler:
                self.queued += 1
            with self._lock:
                self._pending += 1
            self._queue.put(sentence)

    def finish(self) -> None:
        """No more sentences are coming."""
        self._queue.put(_DONE)

    @property
    def idle(self) -> bool:
        """Finished for good: no more sentences will be spoken."""
        return not self._worker.is_alive()

    @property
    def quiet(self) -> bool:
        """Nothing playing or waiting to play right now (more may still come)."""
        with self._lock:
            return self._pending == 0

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            if self._current is not None:
                self._current.stop()
        self._queue.put(_DONE)

    def join(self, timeout: float | None = None) -> None:
        self._worker.join(timeout)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is _DONE or self._cancelled:
                return
            sentence = str(item)
            with self._lock:
                if self._cancelled:
                    return
                playback = self._start(sentence)
                self._current = playback
            if playback is None:
                with self._lock:
                    self._pending -= 1
                continue
            if not self.said:
                self._on_first()
            self.said.append(sentence)
            playback.wait()
            with self._lock:
                self._current = None
                self._pending -= 1
