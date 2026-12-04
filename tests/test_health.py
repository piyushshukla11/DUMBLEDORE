from __future__ import annotations

from pathlib import Path

from dumbledore import health
from dumbledore.config import Settings
from dumbledore.health import (
    FAIL,
    OK,
    WARN,
    check_allowed_roots,
    check_data_dir,
    check_extras,
    check_models,
    check_notifications,
    check_python,
    check_shell_hook,
    local_checks,
    worst,
)


def settings(tmp_path: Path, **kw) -> Settings:
    return Settings(data_dir=tmp_path / "data", allowed_roots=[tmp_path], **kw)


def test_python_version() -> None:
    assert check_python((3, 12)).status == OK
    assert check_python((3, 10)).status == FAIL


def test_models_present_missing_and_latest_tag(tmp_path: Path) -> None:
    s = settings(tmp_path)
    ok = check_models(s, ["qwen2.5:7b", "nomic-embed-text:latest"])
    assert [c.status for c in ok] == [OK, OK]
    none = check_models(s, [])
    assert [c.status for c in none] == [FAIL, WARN]
    assert none[0].hint == "ollama pull qwen2.5:7b"


def test_vision_model_only_checked_when_screen_is_on(tmp_path: Path) -> None:
    assert len(check_models(settings(tmp_path), [])) == 2
    on = check_models(settings(tmp_path, screen_capture=True), [])
    assert [c.name for c in on][-1] == "Vision model"


def test_data_dir_created_private_and_warns_when_loose(tmp_path: Path) -> None:
    s = settings(tmp_path)
    assert check_data_dir(s).status == OK
    (tmp_path / "data").chmod(0o755)
    loose = check_data_dir(s)
    assert loose.status == WARN and "chmod 700" in loose.hint


def test_data_dir_not_writable(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    s = Settings(data_dir=blocker / "sub", allowed_roots=[tmp_path])
    assert check_data_dir(s).status == FAIL


def test_allowed_roots_warning(tmp_path: Path) -> None:
    assert check_allowed_roots(settings(tmp_path)).status == OK
    empty = Settings(data_dir=tmp_path, allowed_roots=[])
    assert check_allowed_roots(empty).status == WARN


def test_shell_hook_detection(tmp_path: Path) -> None:
    missing = check_shell_hook(tmp_path, "/bin/zsh")
    assert missing.status == WARN and "hook print zsh" in missing.hint
    (tmp_path / ".bashrc").write_text('eval "$(dumbledore hook print bash)"\n')
    assert check_shell_hook(tmp_path).status == OK
    assert "fish" in check_shell_hook(Path("/nonexistent"), "/usr/bin/fish").hint


def test_notifications() -> None:
    assert check_notifications(lambda n: "/bin/notify-send").status == OK
    assert check_notifications(lambda n: None).status == WARN


def test_extras_report_missing_backends(tmp_path: Path, monkeypatch) -> None:
    s = settings(tmp_path, screen_capture=True, desktop_control=True)
    checks = {c.name: c for c in check_extras(s, {})}
    assert checks["Screen capture"].status == WARN
    assert checks["Desktop control"].status == WARN
    monkeypatch.setattr(health.importlib.util, "find_spec", lambda n: object())
    assert check_extras(settings(tmp_path), {})[-1].status == OK
    monkeypatch.setattr(health.importlib.util, "find_spec", lambda n: None)
    voice = check_extras(settings(tmp_path), {})[-1]
    assert voice.status == WARN and "-m pip install sounddevice" in voice.hint


def test_local_checks_and_worst(tmp_path: Path) -> None:
    checks = local_checks(settings(tmp_path), home=tmp_path)
    assert {c.name for c in checks} >= {"Python", "Data folder", "Shell hook"}
    assert worst([]) == OK
    assert worst(checks[:1]) == OK
    assert worst([*checks, health.Check("x", FAIL, "")]) == FAIL
    assert worst([health.Check("x", WARN, "")]) == WARN


def test_plugin_checks(tmp_path: Path) -> None:
    from dumbledore.health import check_plugins
    from dumbledore.plugins.state import PluginState, sha256_of

    s = settings(tmp_path, plugins_dir=tmp_path / "plugins")
    assert check_plugins(s) == []  # nothing enabled, nothing to report
    (tmp_path / "plugins").mkdir()
    path = tmp_path / "plugins" / "demo.py"
    path.write_text('NAME = "demo"\n')
    PluginState(s.data_dir).enable("demo", sha256_of(path))
    assert [c.status for c in check_plugins(s)] == [OK]
    path.write_text('NAME = "demo"\n# edited\n')
    (changed,) = check_plugins(s)
    assert changed.status == WARN and "plugin enable demo" in changed.hint
    PluginState(s.data_dir).path.write_text("{broken")
    assert check_plugins(s)[0].status == WARN
