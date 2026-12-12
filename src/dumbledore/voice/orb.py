from __future__ import annotations

import os
import tempfile
from pathlib import Path

# What the on-screen orb is told. Anything else means "hide".
ORB_STATES = {
    "listening": "ready",  # on screen, waiting for you to speak
    "follow-up": "ready",
    "hearing": "hearing",  # you are speaking
    "thinking": "thinking",
    "speaking": "speaking",
    "denied": "denied",
}


def state_path() -> Path:
    """Where the orb reads its state. A private folder, never a shared /tmp name."""
    override = os.environ.get("DUMBLEDORE_ORB_STATE")
    if override:
        return Path(override)
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    base = (
        Path(runtime)
        if runtime
        else Path(tempfile.gettempdir()) / f"dumbledore-{os.getuid()}"
    )
    return base / "dumbledore" / "orb.state"


def orb_word(status: str) -> str:
    return ORB_STATES.get(status, "idle")


def publish(status: str, path: Path | None = None) -> None:
    """Tell the orb what is happening. Never raises: the orb is only a display."""
    target = path or state_path()
    word = orb_word(status)
    try:
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        scratch = target.with_suffix(".tmp")
        scratch.write_text(word + "\n", encoding="utf-8")
        scratch.replace(target)  # atomic, so the orb never reads half a word
    except OSError:
        return


def ensure_state_file(path: Path | None = None) -> None:
    """Create the state file (as "idle") if it is missing, so the orb can watch it."""
    target = path or state_path()
    if not target.exists():
        publish("idle", target)
