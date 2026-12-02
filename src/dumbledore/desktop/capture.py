from __future__ import annotations

import asyncio
import os
import shutil
import signal
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

DEFAULT_QUESTION = "Describe what is on the screen."


MAX_IMAGE_BYTES = 8_000_000
MAX_EDGE = 20_000
CAPTURE_TIMEOUT = 10.0
KEEP_SECONDS = 24 * 3600


class CaptureError(Exception):
    pass


@dataclass(frozen=True)
class Region:
    x: int
    y: int
    w: int
    h: int

    @classmethod
    def parse(cls, text: str) -> Region:
        try:
            x, y, w, h = (int(part) for part in text.split(","))
        except ValueError:
            raise CaptureError("Region must look like x,y,width,height") from None
        if x < 0 or y < 0 or not (0 < w <= MAX_EDGE) or not (0 < h <= MAX_EDGE):
            raise CaptureError("Region values are out of range")
        return cls(x, y, w, h)


def detect_backend(
    env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> str:
    """Pick a screenshot program that matches the running session."""
    env = os.environ if env is None else env
    if env.get("WAYLAND_DISPLAY"):
        if which("grim"):
            return "grim"
        raise CaptureError("On Wayland, install grim to capture the screen.")
    if env.get("DISPLAY"):
        for name in ("maim", "scrot", "import"):
            if which(name):
                return name
        raise CaptureError("On X11, install maim, scrot or ImageMagick.")
    raise CaptureError("No graphical session found (no WAYLAND_DISPLAY or DISPLAY).")


def build_command(
    backend: str, out: Path, region: Region | None = None, scale: float | None = None
) -> list[str]:
    """Build the argument list (never a shell string) for one backend."""
    target = str(out)
    if backend == "grim":
        cmd = ["grim"]
        if scale is not None:
            cmd += ["-s", f"{scale:g}"]
        if region:
            cmd += ["-g", f"{region.x},{region.y} {region.w}x{region.h}"]
        return [*cmd, target]
    if backend == "maim":
        cmd = ["maim"]
        if region:
            cmd += ["-g", f"{region.w}x{region.h}+{region.x}+{region.y}"]
        return [*cmd, target]
    if backend == "scrot":
        cmd = ["scrot", "--overwrite"]
        if region:
            cmd += ["--autoselect", f"{region.x},{region.y},{region.w},{region.h}"]
        return [*cmd, target]
    if backend == "import":
        cmd = ["import", "-window", "root"]
        if region:
            cmd += ["-crop", f"{region.w}x{region.h}+{region.x}+{region.y}"]
        return [*cmd, target]
    raise CaptureError(f"Unknown capture backend: {backend}")


def clean_captures(captures_dir: Path, max_age: float = KEEP_SECONDS) -> int:
    """Delete our own old screenshots. Returns how many were removed."""
    if not captures_dir.is_dir():
        return 0
    cutoff = time.time() - max_age
    removed = 0
    for path in captures_dir.glob("screen-*.png"):
        try:
            if (
                path.is_file()
                and not path.is_symlink()
                and path.stat().st_mtime < cutoff
            ):
                path.unlink()
                removed += 1
        except OSError:
            continue
    return removed


async def capture_screen(
    captures_dir: Path,
    *,
    region: Region | None = None,
    scale: float | None = None,
    backend: str | None = None,
) -> Path:
    backend = backend or detect_backend()
    captures_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(captures_dir, 0o700)
    clean_captures(captures_dir)

    out = captures_dir / f"screen-{int(time.time())}-{uuid.uuid4().hex[:8]}.png"
    cmd = build_command(backend, out, region, scale)
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
    except OSError as exc:
        raise CaptureError(f"Could not start {backend}: {exc}") from exc
    try:
        _, err = await asyncio.wait_for(proc.communicate(), timeout=CAPTURE_TIMEOUT)
    except TimeoutError:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await proc.wait()
        out.unlink(missing_ok=True)
        raise CaptureError(f"{backend} timed out") from None

    if proc.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
        out.unlink(missing_ok=True)
        detail = err.decode("utf-8", errors="replace").strip()[:200]
        raise CaptureError(f"{backend} failed: {detail or 'no image produced'}")
    if out.stat().st_size > MAX_IMAGE_BYTES:
        out.unlink(missing_ok=True)
        raise CaptureError("The image is too large; capture a smaller --region")
    os.chmod(out, 0o600)
    return out
