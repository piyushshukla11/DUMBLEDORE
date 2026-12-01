from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,30}$")
MAX_PLUGIN_BYTES = 200_000
STATE_FILE = "plugins.json"


class PluginError(Exception):
    pass


def check_name(name: str) -> str:
    if not NAME_RE.match(name):
        raise PluginError(
            "Plugin names use lowercase letters, digits and _, start with a letter, "
            "and are at most 31 characters"
        )
    return name


def plugin_path(folder: Path, name: str) -> Path:
    return Path(folder) / f"{check_name(name)}.py"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_file_is_safe(path: Path) -> None:
    """Refuse files another user could have swapped or edited."""
    if path.is_symlink():
        raise PluginError(f"{path.name} is a symlink, refusing")
    if not path.is_file():
        raise PluginError(f"No plugin file at {path}")
    info = path.stat()
    if info.st_size > MAX_PLUGIN_BYTES:
        raise PluginError(f"{path.name} is larger than {MAX_PLUGIN_BYTES} bytes")
    if info.st_mode & 0o022:
        raise PluginError(
            f"{path.name} can be written by other users; run chmod go-w on it"
        )
    if info.st_uid != os.getuid():
        raise PluginError(f"{path.name} belongs to another user")


@dataclass(frozen=True)
class Manifest:
    name: str
    version: str
    description: str


def read_manifest(path: Path) -> Manifest:
    """Read NAME, VERSION and DESCRIPTION without running any plugin code."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError) as exc:
        raise PluginError(f"{path.name} is not valid Python: {exc}") from exc
    found: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if (
                isinstance(target, ast.Name)
                and target.id in {"NAME", "VERSION", "DESCRIPTION"}
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                found[target.id] = node.value.value
    name = found.get("NAME", "")
    if name != path.stem:
        raise PluginError(f"NAME in {path.name} must be {path.stem!r}, not {name!r}")
    return Manifest(
        name=name,
        version=found.get("VERSION", "0"),
        description=found.get("DESCRIPTION", "")[:200],
    )


@dataclass
class Entry:
    sha256: str
    auto_read: bool = False


class PluginState:
    """Which plugins the user enabled, pinned to the exact file contents."""

    def __init__(self, data_dir: Path) -> None:
        self.path = Path(data_dir) / STATE_FILE

    def load(self) -> dict[str, Entry]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except ValueError as exc:
            raise PluginError(f"{self.path} is corrupt: {exc}") from exc
        entries: dict[str, Entry] = {}
        for name, item in raw.items():
            if (
                NAME_RE.match(name)
                and isinstance(item, dict)
                and isinstance(item.get("sha256"), str)
            ):
                entries[name] = Entry(
                    item["sha256"], bool(item.get("auto_read", False))
                )
        return entries

    def _save(self, entries: dict[str, Entry]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".plugins-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        n: {"sha256": e.sha256, "auto_read": e.auto_read}
                        for n, e in entries.items()
                    },
                    handle,
                    indent=2,
                )
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def enable(self, name: str, sha256: str, *, auto_read: bool = False) -> None:
        entries = self.load()
        entries[check_name(name)] = Entry(sha256, auto_read)
        self._save(entries)

    def disable(self, name: str) -> bool:
        entries = self.load()
        if name not in entries:
            return False
        del entries[name]
        self._save(entries)
        return True

    def status(self, folder: Path, name: str) -> str:
        """'disabled', 'enabled' or 'changed' (file edited since it was enabled)."""
        entry = self.load().get(name)
        if entry is None:
            return "disabled"
        try:
            return (
                "enabled"
                if sha256_of(plugin_path(folder, name)) == entry.sha256
                else "changed"
            )
        except (OSError, PluginError):
            return "changed"
