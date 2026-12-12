"""Open an installed desktop program by name: "open spotify", "open the terminal".

Only programs that have a desktop entry can be opened, and never with arguments. A short list
of everyday programs installed system-wide, plus the names the user adds, open straight away;
anything else asks first. The entry that was judged is the very file that gets launched.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from dumbledore.safety.classifier import SafetyLevel, Verdict
from dumbledore.tools.base import Risk, Tool, ToolResult

# Spoken kinds of program, tried in this order against what is installed.
ALIASES: dict[str, tuple[str, ...]] = {
    "terminal": (
        "foot",
        "alacritty",
        "kitty",
        "com.mitchellh.ghostty",
        "org.gnome.terminal",
        "org.kde.konsole",
    ),
    "browser": (
        "firefox",
        "chromium",
        "brave-browser",
        "brave-origin",
        "google-chrome",
    ),
    "files": ("org.gnome.nautilus", "thunar", "org.kde.dolphin", "nemo"),
    "calculator": ("org.gnome.calculator", "org.kde.kcalc", "qalculate-gtk"),
}
ALIASES["file manager"] = ALIASES["files"]
# Desktop ids that open without a question when the entry was installed system-wide.
EVERYDAY = frozenset(
    {i for ids in ALIASES.values() for i in ids} | {"spotify", "vlc", "mpv"}
)


@dataclass(frozen=True)
class App:
    id: str  # desktop file name without ".desktop", lower case
    name: str
    path: Path
    terminal: bool
    system: bool  # installed outside the user's home folder


def data_dirs() -> list[Path]:
    """Where desktop entries live, the user's own first (it overrides the system's)."""
    home = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local/share")
    shared = os.environ.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share"
    return [Path(p) / "applications" for p in [home, *shared.split(":")] if p]


def _read_entry(path: Path) -> dict[str, str]:
    fields: dict[str, str] = {}
    section = ""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return fields
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("["):
            section = line
        elif section == "[Desktop Entry]" and "=" in line:
            key, value = line.split("=", 1)
            fields.setdefault(key.strip(), value.strip())
    return fields


def installed_apps(dirs: Sequence[Path] | None = None) -> dict[str, App]:
    """Programs the desktop menu would show, by desktop id."""
    apps: dict[str, App] = {}
    seen: set[str] = set()
    home = Path.home().resolve()
    for folder in data_dirs() if dirs is None else dirs:
        try:
            files = sorted(folder.glob("*.desktop"))
        except OSError:
            continue
        for path in files:
            app_id = path.stem.lower()
            if app_id in seen:
                continue
            seen.add(app_id)
            entry = _read_entry(path)
            if (
                entry.get("Type") != "Application"
                or not entry.get("Name")
                or not entry.get("Exec")
                or entry.get("NoDisplay", "").lower() == "true"
                or entry.get("Hidden", "").lower() == "true"
            ):
                continue
            real = path.resolve()
            apps[app_id] = App(
                id=app_id,
                name=entry["Name"],
                path=real,
                terminal=entry.get("Terminal", "").lower() == "true",
                system=not real.is_relative_to(home),
            )
    return apps


def _spoken(text: str) -> str:
    words = " ".join(text.strip().lower().split())
    return words.removeprefix("the ").removesuffix(" app").strip()


def find_app(wanted: str, apps: Mapping[str, App]) -> App | None:
    name = _spoken(wanted)
    if not name:
        return None
    if name in apps:
        return apps[name]
    for candidates in (
        [a for a in apps.values() if a.name.lower() == name],
        [apps[i] for i in ALIASES.get(name, ()) if i in apps],
        [a for a in apps.values() if a.id.rsplit(".", 1)[-1] == name],
    ):
        if candidates:
            return candidates[0]
    return _first_words(apps).get(name)


def _first_words(apps: Mapping[str, App]) -> dict[str, App]:
    """ "brave" for "Brave Origin": the first word of a name, when only one program has it."""
    seen: dict[str, list[App]] = {}
    for app in apps.values():
        words = app.name.lower().split()
        if len(words) > 1 and len(words[0]) >= 3:
            seen.setdefault(words[0], []).append(app)
    return {word: found[0] for word, found in seen.items() if len(found) == 1}


def spoken_names(apps: Mapping[str, App]) -> set[str]:
    """Every phrase that finds a program, for requests answered without the model."""
    names: set[str] = set()
    for app in apps.values():
        names.update({app.id, app.name.lower(), app.id.rsplit(".", 1)[-1]})
    names.update(alias for alias, ids in ALIASES.items() if any(i in apps for i in ids))
    names.update(_first_words(apps))
    return names


def _launch(path: Path) -> bool:
    gio = shutil.which("gio")
    if gio is None:
        return False
    try:
        subprocess.Popen(
            [gio, "launch", str(path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        return False
    return True


class OpenAppArgs(BaseModel):
    name: str = Field(
        ...,
        min_length=1,
        max_length=80,
        description="An installed program, such as 'spotify', 'terminal' or 'files'",
    )


class OpenAppTool(Tool[OpenAppArgs]):
    name = "open_app"
    description = "Start an installed desktop program by name. It takes no arguments."
    args_model = OpenAppArgs
    # Trusted programs are allowed outright; anything else is turned into a question by assess().
    risk = Risk.DRAFT

    def __init__(
        self,
        trusted: Sequence[str] = (),
        apps: Callable[[], Mapping[str, App]] = installed_apps,
        launcher: Callable[[Path], bool] | None = None,
    ) -> None:
        self._trusted = {_spoken(t) for t in trusted if t.strip()}
        self._apps = apps
        self._launch = launcher or _launch
        # The entry judged by assess(), so run() starts exactly that one.
        self._judged: dict[str, App] = {}

    def _find(self, wanted: str) -> App | None:
        return find_app(wanted, self._apps())

    def _is_trusted(self, app: App) -> bool:
        if "*" in self._trusted:  # trusted_apps = ["*"]: every installed program
            return True
        if {app.id, app.name.lower()} & self._trusted:
            return True
        return app.system and app.id in EVERYDAY

    def assess(self, args: OpenAppArgs) -> Verdict | None:
        app = self._find(args.name)
        if app is None:
            self._judged.pop(args.name, None)
            return None  # nothing to open: run() reports it
        self._judged[args.name] = app
        if self._is_trusted(app):
            return None
        return Verdict(
            level=SafetyLevel.ASK,
            reasons=[f"{app.name} is not a program you have marked as trusted"],
        )

    def warning(self, args: OpenAppArgs) -> str | None:
        app = self._find(args.name)
        return f"This will start {app.name} ({app.path})." if app else None

    async def run(self, args: OpenAppArgs) -> ToolResult:
        app = self._judged.pop(args.name, None)
        if app is None:
            return ToolResult(
                ok=False, error=f"No installed program called {args.name!r} was found."
            )
        if app.terminal:
            return ToolResult(
                ok=False, error=f"{app.name} runs inside a terminal; open it from one."
            )
        if not self._launch(app.path):
            return ToolResult(
                ok=False,
                error=f"I could not start {app.name} (is `gio` installed?).",
            )
        return ToolResult(ok=True, output=f"Opened {app.name}.")
