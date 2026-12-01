from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from dumbledore.config import Settings
from dumbledore.plugins.state import (
    PluginError,
    PluginState,
    check_file_is_safe,
    check_name,
    plugin_path,
    read_manifest,
    sha256_of,
)

GOOD = 'NAME = "hello"\nVERSION = "1.2"\nDESCRIPTION = "Says hello"\n'


def write(folder: Path, name: str, text: str = GOOD, mode: int = 0o644) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.py"
    path.write_text(text)
    path.chmod(mode)
    return path


@pytest.mark.parametrize("name", ["hello", "a", "my_plugin2"])
def test_good_names(name: str) -> None:
    assert check_name(name) == name


@pytest.mark.parametrize(
    "name", ["", "Hello", "1abc", "a-b", "a.b", "../x", "a b", "x" * 40]
)
def test_bad_names(name: str) -> None:
    with pytest.raises(PluginError):
        check_name(name)


def test_plugin_path_cannot_escape(tmp_path: Path) -> None:
    with pytest.raises(PluginError):
        plugin_path(tmp_path, "../evil")
    assert plugin_path(tmp_path, "ok") == tmp_path / "ok.py"


def test_manifest_is_read_without_running_code(tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    path = write(tmp_path, "hello", f'open({str(marker)!r}, "w")\n{GOOD}')
    manifest = read_manifest(path)
    assert (manifest.name, manifest.version, manifest.description) == (
        "hello",
        "1.2",
        "Says hello",
    )
    assert not marker.exists()


def test_manifest_errors(tmp_path: Path) -> None:
    with pytest.raises(PluginError, match="must be"):
        read_manifest(write(tmp_path, "hello", 'NAME = "other"\n'))
    with pytest.raises(PluginError, match="valid Python"):
        read_manifest(write(tmp_path, "broken", "def (:\n"))
    with pytest.raises(PluginError, match="must be"):
        read_manifest(write(tmp_path, "dyn", 'NAME = "d" + "yn"\n'))


def test_file_safety_checks(tmp_path: Path) -> None:
    good = write(tmp_path, "good")
    check_file_is_safe(good)
    with pytest.raises(PluginError, match="other users"):
        check_file_is_safe(write(tmp_path, "open", mode=0o666))
    with pytest.raises(PluginError, match="other users"):
        check_file_is_safe(write(tmp_path, "grp", mode=0o664))
    link = tmp_path / "link.py"
    link.symlink_to(good)
    with pytest.raises(PluginError, match="symlink"):
        check_file_is_safe(link)
    with pytest.raises(PluginError, match="No plugin"):
        check_file_is_safe(tmp_path / "missing.py")
    big = write(tmp_path, "big", "x = 1\n" * 100_000)
    with pytest.raises(PluginError, match="larger"):
        check_file_is_safe(big)


def test_state_enable_disable_roundtrip(tmp_path: Path) -> None:
    state = PluginState(tmp_path / "data")
    assert state.load() == {}
    state.enable("hello", "abc", auto_read=True)
    entry = state.load()["hello"]
    assert entry.sha256 == "abc" and entry.auto_read is True
    assert stat.S_IMODE(state.path.stat().st_mode) == 0o600
    assert state.disable("hello") and not state.disable("hello")
    assert state.load() == {}


def test_status_detects_edits(tmp_path: Path) -> None:
    folder = tmp_path / "plugins"
    path = write(folder, "hello")
    state = PluginState(tmp_path / "data")
    assert state.status(folder, "hello") == "disabled"
    state.enable("hello", sha256_of(path))
    assert state.status(folder, "hello") == "enabled"
    path.write_text(GOOD + "# sneaky edit\n")
    assert state.status(folder, "hello") == "changed"
    path.unlink()
    assert state.status(folder, "hello") == "changed"


def test_state_ignores_junk_and_rejects_corrupt(tmp_path: Path) -> None:
    state = PluginState(tmp_path)
    state.path.write_text(
        json.dumps({"../x": {"sha256": "a"}, "ok": {"sha256": "b"}, "bad": 3})
    )
    assert set(state.load()) == {"ok"}
    state.path.write_text("{not json")
    with pytest.raises(PluginError, match="corrupt"):
        state.load()


def test_default_plugin_folder_sits_next_to_the_config(tmp_path: Path) -> None:
    s = Settings(config_file=tmp_path / "conf" / "config.toml")
    assert s.plugin_folder == tmp_path / "conf" / "plugins"
    custom = Settings(plugins_dir=tmp_path / "mine")
    assert custom.plugin_folder == tmp_path / "mine"


def test_uid_check_is_part_of_safety(tmp_path: Path, monkeypatch) -> None:
    path = write(tmp_path, "x")
    monkeypatch.setattr(os, "getuid", lambda: os.stat(path).st_uid + 1)
    with pytest.raises(PluginError, match="another user"):
        check_file_is_safe(path)
