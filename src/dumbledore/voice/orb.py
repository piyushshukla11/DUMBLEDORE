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
    "asking": "asking",  # a yes or no is wanted from you
    # What a tool is doing while it runs (see tool_state).
    "looking": "looking",  # the whole screen is being captured
    "reading": "reading",  # the words around the pointer, or the highlight
    "opening": "opening",  # a program or website is being opened
    "writing": "writing",  # a file is being written or moved
    "searching": "searching",  # files, folders, notes or git are being looked through
}

# Which animation each tool shows while it runs. Tools not listed keep "thinking".
TOOL_STATES = {
    "look_at_screen": "looking",
    "read_highlighted": "reading",
    "open_site": "opening",
    "open_app": "opening",
    "desktop_open_app": "opening",
    "write_file": "writing",
    "move_file": "writing",
    "apply_patch": "writing",
    "remember": "writing",
    "add_reminder": "writing",
    "find_file": "searching",
    "search_files": "searching",
    "list_dir": "searching",
    "read_file": "searching",
    "recall": "searching",
    "list_reminders": "searching",
    "git_status": "searching",
    "git_log": "searching",
    "git_diff": "searching",
}


# States in which the screen is captured: the orb vanishes for a moment first.
CAPTURE_STATES = frozenset({"looking", "reading"})
HIDE_SECONDS = 0.15


def tool_state(tool: str) -> str:
    """The orb state to show while `tool` runs."""
    return TOOL_STATES.get(tool, "thinking")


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
