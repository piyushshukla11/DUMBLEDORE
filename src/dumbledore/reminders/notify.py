from __future__ import annotations

import re
import shutil
import subprocess

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def _clean(text: str, limit: int) -> str:
    return _CONTROL_RE.sub("", text)[:limit]


def send_notification(title: str, body: str) -> bool:
    """Show a desktop notification with notify-send. Returns False if it can't."""
    exe = shutil.which("notify-send")
    if exe is None:
        return False
    try:
        # List arguments and "--" so the text can never be read as an option.
        done = subprocess.run(
            [exe, "--app-name=Dumbledore", "--", _clean(title, 80), _clean(body, 300)],
            timeout=5,
            capture_output=True,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0
