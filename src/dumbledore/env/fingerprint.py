from __future__ import annotations

import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

from pydantic import BaseModel, Field

_COMMON_TOOLS = (
    "docker",
    "python3",
    "node",
    "cargo",
    "go",
    "git",
    "rg",
    "fd",
    "jq",
    "tmux",
    "nvim",
)
_PACKAGE_MANAGERS = ("apt", "pacman", "dnf", "zypper", "brew")
_CACHE_TTL_SECONDS = 60.0

_cached_render: str | None = None
_cached_at: float = 0.0
_cached_cwd: str = ""


class EnvironmentFingerprint(BaseModel):
    distro: str = "Linux"
    kernel: str = ""
    arch: str = ""
    shell: str = "unknown"
    term: str = "unknown"
    package_manager: str | None = None
    cwd: str = ""
    git_branch: str | None = None
    git_dirty: bool | None = None
    tools: list[str] = Field(default_factory=list)


def parse_os_release(text: str) -> str:
    fields: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        fields[key.strip()] = val.strip().strip('"').strip("'")
    return fields.get("PRETTY_NAME") or fields.get("NAME") or "Linux"


def _detect_distro(os_release_path: Path = Path("/etc/os-release")) -> str:
    try:
        if os_release_path.is_file():
            return parse_os_release(os_release_path.read_text(encoding="utf-8"))
    except OSError:
        pass
    return platform.system() or "Linux"


def _detect_package_manager() -> str | None:
    for pm in _PACKAGE_MANAGERS:
        if shutil.which(pm) is not None:
            return pm
    return None


def _detect_git_state(cwd: Path) -> tuple[str | None, bool | None]:
    if shutil.which("git") is None:
        return None, None
    try:
        branch_proc = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
        if branch_proc.returncode != 0:
            return None, None
        branch = branch_proc.stdout.strip() or None

        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
        dirty = (
            bool(status_proc.stdout.strip()) if status_proc.returncode == 0 else None
        )
        return branch, dirty
    except (OSError, subprocess.TimeoutExpired):
        return None, None


def collect_fingerprint(
    *,
    cwd: Path | None = None,
    os_release_path: Path = Path("/etc/os-release"),
) -> EnvironmentFingerprint:
    resolved_cwd = (cwd or Path.cwd()).resolve()
    shell_path = os.environ.get("SHELL", "")
    shell_name = Path(shell_path).name if shell_path else "unknown"
    term_name = os.environ.get("TERM", "unknown") or "unknown"
    branch, dirty = _detect_git_state(resolved_cwd)
    tools = [name for name in _COMMON_TOOLS if shutil.which(name) is not None]

    return EnvironmentFingerprint(
        distro=_detect_distro(os_release_path),
        kernel=platform.release(),
        arch=platform.machine(),
        shell=shell_name,
        term=term_name,
        package_manager=_detect_package_manager(),
        cwd=str(resolved_cwd),
        git_branch=branch,
        git_dirty=dirty,
        tools=tools,
    )


def format_fingerprint(fp: EnvironmentFingerprint) -> str:
    lines = [
        f"OS: {fp.distro} ({fp.kernel}, {fp.arch})",
        f"Shell: {fp.shell} | Term: {fp.term}",
        f"Package manager: {fp.package_manager or 'none'}",
        f"CWD: {fp.cwd}",
    ]
    if fp.git_branch is not None:
        dirty_str = "yes" if fp.git_dirty else "no"
        lines.append(f"Git: {fp.git_branch} (dirty: {dirty_str})")
    lines.append(f"Tools: {', '.join(fp.tools) if fp.tools else 'none'}")
    return "\n".join(lines)


def clear_cache() -> None:
    global _cached_render, _cached_at
    _cached_render = None
    _cached_at = 0.0


def render(*, use_cache: bool = True) -> str:
    global _cached_render, _cached_at, _cached_cwd
    now = time.monotonic()
    cwd = os.getcwd()
    if (
        use_cache
        and _cached_render is not None
        and _cached_cwd == cwd
        and (now - _cached_at) < _CACHE_TTL_SECONDS
    ):
        return _cached_render

    text = format_fingerprint(collect_fingerprint())
    if use_cache:
        _cached_render = text
        _cached_at = now
        _cached_cwd = cwd
    return text
