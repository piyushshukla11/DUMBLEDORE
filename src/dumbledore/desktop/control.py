from __future__ import annotations

import asyncio
import os
import re
import shutil
import signal
import subprocess
import time
from collections.abc import Callable, Mapping
from pathlib import Path

from dumbledore.reminders.notify import send_notification
from dumbledore.safety.redaction import redact_secrets

MAX_COORD = 20_000
MAX_TYPE_CHARS = 500
ACTION_TIMEOUT = 5.0
STOP_FILE = "desktop.stop"

_MODIFIERS = {"ctrl", "shift", "alt", "super"}
_NAMED_KEYS = {
    "enter": "Return",
    "return": "Return",
    "tab": "Tab",
    "escape": "Escape",
    "esc": "Escape",
    "space": "space",
    "backspace": "BackSpace",
    "delete": "Delete",
    "up": "Up",
    "down": "Down",
    "left": "Left",
    "right": "Right",
    "home": "Home",
    "end": "End",
    "pageup": "Prior",
    "pagedown": "Next",
}
_FUNCTION_KEY_RE = re.compile(r"^f([1-9]|1[0-2])$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_APP_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,63}$")
_BUTTONS = {"left": ("1", "0xC0"), "middle": ("2", "0xC2"), "right": ("3", "0xC1")}


class ControlError(Exception):
    pass


class Blocked(ControlError):
    pass


def parse_key(combo: str) -> tuple[list[str], str]:
    """Split 'ctrl+shift+t' into (modifiers, key). Raises for anything unknown."""
    parts = [p.strip().lower() for p in combo.split("+")]
    if not parts or any(not p for p in parts):
        raise ControlError(f"Not a key combination: {combo!r}")
    *mods, key = parts
    if any(m not in _MODIFIERS for m in mods) or len(set(mods)) != len(mods):
        raise ControlError(f"Unknown or repeated modifier in {combo!r}")
    if key in _NAMED_KEYS:
        name = _NAMED_KEYS[key]
    elif _FUNCTION_KEY_RE.match(key):
        name = key.upper()
    elif len(key) == 1 and key.isascii() and key.isalnum():
        name = key
    else:
        raise ControlError(f"Unsupported key {key!r}")
    return mods, name


def key_warning(combo: str) -> tuple[str, str | None]:
    """Return ('ok'|'high'|'block', reason)."""
    mods, name = parse_key(combo)
    if (
        "ctrl" in mods
        and "alt" in mods
        and (name in {"Delete", "BackSpace"} or name.startswith("F"))
    ):
        return "block", "this would log out or switch to a text console"
    if name in {"Return", "Delete", "BackSpace"}:
        return "high", f"{name} can submit or delete things"
    if "super" in mods or ("ctrl" in mods and "alt" in mods):
        return "high", "this shortcut talks to the window manager"
    return "ok", None


def check_text(text: str) -> None:
    if not text:
        raise ControlError("Nothing to type")
    if len(text) > MAX_TYPE_CHARS:
        raise ControlError(f"Text is longer than {MAX_TYPE_CHARS} characters")
    if _CONTROL_RE.search(text):
        raise ControlError("Text may not contain control characters; use a key action")
    if redact_secrets(text) != text:
        raise Blocked("The text looks like a secret. Type it yourself.")


def detect_input_backend(
    env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> str:
    env = os.environ if env is None else env
    if env.get("WAYLAND_DISPLAY"):
        if which("ydotool"):
            return "ydotool"
        raise ControlError("On Wayland, install ydotool (and run ydotoold).")
    if env.get("DISPLAY"):
        if which("xdotool"):
            return "xdotool"
        raise ControlError("On X11, install xdotool.")
    raise ControlError("No graphical session found.")


def click_commands(backend: str, x: int, y: int, button: str) -> list[list[str]]:
    if not (0 <= x <= MAX_COORD and 0 <= y <= MAX_COORD):
        raise ControlError("Coordinates are out of range")
    if button not in _BUTTONS:
        raise ControlError(f"Unknown button {button!r}")
    xdo, ydo = _BUTTONS[button]
    if backend == "xdotool":
        return [["xdotool", "mousemove", str(x), str(y), "click", xdo]]
    if backend == "ydotool":
        return [
            ["ydotool", "mousemove", "--absolute", "-x", str(x), "-y", str(y)],
            ["ydotool", "click", ydo],
        ]
    raise ControlError(f"Unknown backend {backend!r}")


def type_commands(
    backend: str, text: str, which: Callable[[str], str | None] = shutil.which
) -> list[list[str]]:
    check_text(text)
    if backend == "xdotool":
        return [["xdotool", "type", "--delay", "20", "--", text]]
    if backend == "ydotool":
        # wtype handles any keyboard layout better, so prefer it when present.
        if which("wtype"):
            return [["wtype", "--", text]]
        return [["ydotool", "type", "--", text]]
    raise ControlError(f"Unknown backend {backend!r}")


def key_commands(
    backend: str, combo: str, which: Callable[[str], str | None] = shutil.which
) -> list[list[str]]:
    mods, name = parse_key(combo)
    if backend == "xdotool":
        return [["xdotool", "key", "+".join([*mods, name])]]
    if backend == "ydotool" and which("wtype"):
        cmd = ["wtype"]
        for mod in mods:
            cmd += ["-M", mod]
        cmd += ["-k", name]
        for mod in reversed(mods):
            cmd += ["-m", mod]
        return [cmd]
    raise ControlError("Pressing keys on Wayland needs wtype installed.")


async def _run(cmd: list[str]) -> None:
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
    except OSError as exc:
        raise ControlError(f"Could not start {cmd[0]}: {exc}") from exc
    try:
        _, err = await asyncio.wait_for(proc.communicate(), timeout=ACTION_TIMEOUT)
    except TimeoutError:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await proc.wait()
        raise ControlError(f"{cmd[0]} timed out") from None
    if proc.returncode != 0:
        detail = err.decode("utf-8", errors="replace").strip()[:200]
        raise ControlError(f"{cmd[0]} failed: {detail or proc.returncode}")


def resolve_app(name: str, which: Callable[[str], str | None] = shutil.which) -> str:
    if not _APP_RE.match(name):
        raise ControlError("App names may only use letters, digits and . _ + -")
    found = which(name)
    if found is None:
        raise ControlError(f"No program called {name!r} was found")
    return found


class ControlSession:
    """Guards one run of desktop actions: kill switch, countdown and a cap."""

    def __init__(
        self,
        data_dir: Path,
        *,
        max_actions: int = 20,
        countdown: float = 3.0,
        min_interval: float = 0.5,
        notify: Callable[[str, str], bool] = send_notification,
        sleep: Callable[[float], object] = time.sleep,
        runner: Callable[[list[str]], object] | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.max_actions = max_actions
        self.countdown = countdown
        self.min_interval = min_interval
        self._notify = notify
        self._sleep = sleep
        self._runner = runner or _run
        self.count = 0
        self._last = 0.0

    @property
    def stop_file(self) -> Path:
        return self.data_dir / STOP_FILE

    def stopped(self) -> bool:
        return self.stop_file.exists()

    async def perform(self, commands: list[list[str]]) -> None:
        if self.stopped():
            raise Blocked(
                "Desktop control is stopped. Run `dumbledore desktop resume`."
            )
        if self.count >= self.max_actions:
            raise Blocked(
                f"Reached the limit of {self.max_actions} actions for this run"
            )
        if self.count == 0 and self.countdown > 0:
            self._notify(
                "Dumbledore",
                f"Taking control of the mouse and keyboard in {self.countdown:g}s. "
                "Run `dumbledore desktop stop` to cancel.",
            )
            await asyncio.to_thread(self._sleep, self.countdown)
            if self.stopped():
                raise Blocked("Stopped during the countdown")
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            await asyncio.to_thread(self._sleep, wait)
        self.count += 1
        for cmd in commands:
            result = self._runner(cmd)
            if asyncio.iscoroutine(result):
                await result
        self._last = time.monotonic()


def launch_app(path: str) -> None:
    subprocess.Popen(
        [path],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
