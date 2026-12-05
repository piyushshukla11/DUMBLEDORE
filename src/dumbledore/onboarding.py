from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dumbledore.config import (
    DEFAULT_BASE_URL,
    DEFAULT_EMBED_MODEL,
    DEFAULT_MODEL,
    DEFAULT_VISION_MODEL,
)

STARTER_CONFIG = f"""\
# Dumbledore settings. Everything here is optional: delete a line to get the default.
# Environment variables (DUMBLEDORE_<NAME>) override this file.

# model = "{DEFAULT_MODEL}"
# embed_model = "{DEFAULT_EMBED_MODEL}"
# base_url = "{DEFAULT_BASE_URL}"

# Folders the assistant may read and write. Defaults to the folder you run it in.
# allowed_roots = ["~/projects"]

# Run read-only commands the safety checker marks as safe without asking.
# auto_run_safe = false

# Features that are off until you turn them on.
# screen_capture = false
# desktop_control = false
# vision_model = "{DEFAULT_VISION_MODEL}"

# Voice (needs extra packages: `dumbledore voice status` shows how to install them)
# wake_word = "hey_jarvis"
# speak_replies = false
"""


def write_starter_config(path: Path) -> bool:
    """Create the settings file if it does not exist. Returns True if written."""
    path = Path(path)
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(STARTER_CONFIG)
    return True


class PullProgress:
    """Turns Ollama's progress messages into a few readable lines."""

    def __init__(self) -> None:
        self._last_status = ""
        self._last_bucket = -1

    def line(self, message: dict[str, Any]) -> str | None:
        status = str(message.get("status", ""))
        total, done = message.get("total"), message.get("completed")
        if isinstance(total, int) and isinstance(done, int) and total > 0:
            bucket = int(done * 10 / total)
            key = f"{status}:{bucket}"
            if key == f"{self._last_status}:{self._last_bucket}":
                return None
            self._last_status, self._last_bucket = status, bucket
            return f"{status}: {bucket * 10}%"
        if status and status != self._last_status:
            self._last_status, self._last_bucket = status, -1
            return status
        return None
