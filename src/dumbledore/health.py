from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from dumbledore.config import Settings
from dumbledore.extras import install_command

OK, WARN, FAIL = "ok", "warn", "fail"


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str
    hint: str = ""


_HOOK_MARKERS = (
    "dumbledore hook print",
    "dumbledore.bash",
    "dumbledore.zsh",
    "dumbledore.fish",
)
_RC_FILES = (
    ".bashrc",
    ".zshrc",
    ".config/fish/config.fish",
    ".bash_profile",
    ".profile",
)


def check_python(version: tuple[int, int] | None = None) -> Check:
    major, minor = version or sys.version_info[:2]
    if (major, minor) >= (3, 11):
        return Check("Python", OK, f"{major}.{minor}")
    return Check(
        "Python", FAIL, f"{major}.{minor}", "Dumbledore needs Python 3.11 or newer."
    )


def model_is_present(target: str, available: list[str]) -> bool:
    """Is the model on the server? Ollama adds ':latest'; llama-server lists the file path."""
    if target in available or (":" not in target and f"{target}:latest" in available):
        return True
    want = target.removesuffix(".gguf")
    return any(
        item.replace("\\", "/").rsplit("/", 1)[-1].removesuffix(".gguf") == want
        for item in available
    )


def check_models(settings: Settings, available: list[str]) -> list[Check]:
    def fix(name: str) -> str:
        if settings.backend == "ollama":
            return f"ollama pull {name}"
        return f"Load {name} in your model server (see `dumbledore model serve`)."

    def present(name: str) -> bool:
        return model_is_present(name, available)

    checks = []
    if present(settings.model):
        checks.append(Check("Chat model", OK, settings.model))
    else:
        checks.append(
            Check(
                "Chat model",
                FAIL,
                f"{settings.model} is not installed",
                fix(settings.model),
            )
        )
    if present(settings.embed_model):
        checks.append(Check("Search embeddings", OK, settings.embed_model))
    else:
        checks.append(
            Check(
                "Search embeddings",
                WARN,
                f"{settings.embed_model} is not installed (search falls back to keywords)",
                fix(settings.embed_model),
            )
        )
    if settings.fast_model and not settings.fast_base_url:
        if present(settings.fast_model):
            checks.append(Check("Fast model", OK, settings.fast_model))
        else:
            checks.append(
                Check(
                    "Fast model",
                    WARN,
                    f"{settings.fast_model} is not installed (the main model will answer alone)",
                    fix(settings.fast_model),
                )
            )
    if settings.screen_capture:
        if present(settings.vision_model):
            checks.append(Check("Vision model", OK, settings.vision_model))
        else:
            checks.append(
                Check(
                    "Vision model",
                    WARN,
                    f"{settings.vision_model} is not installed",
                    fix(settings.vision_model),
                )
            )
    return checks


def check_data_dir(settings: Settings) -> Check:
    path = settings.data_dir
    try:
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
        probe = path / ".write-test"
        probe.write_text("x")
        probe.unlink()
    except OSError as exc:
        return Check("Data folder", FAIL, f"{path} is not writable: {exc}")
    loose = path.stat().st_mode & 0o077
    if loose:
        return Check(
            "Data folder",
            WARN,
            f"{path} is readable by other users",
            f"chmod 700 {path}",
        )
    return Check("Data folder", OK, str(path))


def check_allowed_roots(settings: Settings) -> Check:
    if settings.allowed_roots:
        return Check(
            "Allowed folders", OK, ", ".join(str(p) for p in settings.allowed_roots)
        )
    return Check(
        "Allowed folders",
        WARN,
        "none (you are in your home folder or /)",
        "cd into a project, or set DUMBLEDORE_ALLOWED_ROOTS",
    )


def check_shell_hook(home: Path, shell: str | None = None) -> Check:
    for rc in _RC_FILES:
        path = home / rc
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        if any(marker in text for marker in _HOOK_MARKERS):
            return Check("Shell hook", OK, f"found in {rc}")
    name = Path(shell or os.environ.get("SHELL", "bash")).name
    return Check(
        "Shell hook",
        WARN,
        "not installed (needed for `dumbledore fix`)",
        f'add this to your shell rc: eval "$(dumbledore hook print {name})"'
        if name != "fish"
        else "add this to config.fish: dumbledore hook print fish | source",
    )


def check_notifications(which: Callable[[str], str | None] = shutil.which) -> Check:
    if which("notify-send"):
        return Check("Reminder notifications", OK, "notify-send found")
    return Check(
        "Reminder notifications",
        WARN,
        "notify-send not found; reminders will only print",
        "install libnotify",
    )


def check_extras(
    settings: Settings, env: Mapping[str, str] | None = None
) -> list[Check]:
    env = os.environ if env is None else env
    checks: list[Check] = []
    if settings.screen_capture:
        from dumbledore.desktop.capture import CaptureError, detect_backend

        try:
            checks.append(Check("Screen capture", OK, detect_backend(env)))
        except CaptureError as exc:
            checks.append(Check("Screen capture", WARN, str(exc)))
    if settings.desktop_control:
        from dumbledore.desktop.control import ControlError, detect_input_backend

        try:
            checks.append(Check("Desktop control", OK, detect_input_backend(env)))
        except ControlError as exc:
            checks.append(Check("Desktop control", WARN, str(exc)))
    missing = [
        pkg
        for pkg, mod in (
            ("sounddevice", "sounddevice"),
            ("numpy", "numpy"),
            ("openwakeword", "openwakeword"),
            ("faster-whisper", "faster_whisper"),
        )
        if importlib.util.find_spec(mod) is None
    ]
    if missing:
        checks.append(
            Check(
                "Voice (optional)",
                WARN,
                "not installed: " + ", ".join(missing),
                install_command("voice"),
            )
        )
    else:
        checks.append(Check("Voice (optional)", OK, "packages installed"))
    return checks


def check_plugins(settings: Settings) -> list[Check]:
    """Enabled plugins whose file was edited or removed are skipped; say so."""
    from dumbledore.plugins.state import PluginError, PluginState

    try:
        state = PluginState(settings.data_dir)
        names = sorted(state.load())
    except (OSError, PluginError) as exc:
        return [Check("Plugins", WARN, f"could not read the plugin list: {exc}")]
    if not names:
        return []
    checks = []
    for name in names:
        status = state.status(settings.plugin_folder, name)
        if status == "enabled":
            checks.append(Check(f"Plugin {name}", OK, "enabled"))
        else:
            checks.append(
                Check(
                    f"Plugin {name}",
                    WARN,
                    "edited or missing since you enabled it, so it is not loaded",
                    f"dumbledore plugin show {name}  (then: dumbledore plugin enable {name})",
                )
            )
    return checks


def local_checks(settings: Settings, home: Path | None = None) -> list[Check]:
    """Everything that does not need Ollama to be running."""
    return [
        check_python(),
        check_data_dir(settings),
        check_allowed_roots(settings),
        check_shell_hook(home or Path.home()),
        check_notifications(),
        *check_extras(settings),
        *check_plugins(settings),
    ]


def worst(checks: list[Check]) -> str:
    statuses = {c.status for c in checks}
    return FAIL if FAIL in statuses else WARN if WARN in statuses else OK
