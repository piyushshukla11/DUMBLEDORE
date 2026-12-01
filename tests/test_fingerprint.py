from __future__ import annotations

from pathlib import Path

import pytest

from dumbledore.env.fingerprint import (
    clear_cache,
    collect_fingerprint,
    format_fingerprint,
    parse_os_release,
    render,
)

UBUNTU_OS_RELEASE = """\
PRETTY_NAME="Ubuntu 24.04.1 LTS"
NAME="Ubuntu"
VERSION_ID="24.04"
"""

ARCH_OS_RELEASE = """\
NAME="Arch Linux"
PRETTY_NAME="Arch Linux"
ID=arch
"""

FEDORA_OS_RELEASE = """\
NAME="Fedora Linux"
VERSION="41 (Workstation Edition)"
PRETTY_NAME="Fedora Linux 41 (Workstation Edition)"
"""


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (UBUNTU_OS_RELEASE, "Ubuntu 24.04.1 LTS"),
        (ARCH_OS_RELEASE, "Arch Linux"),
        (FEDORA_OS_RELEASE, "Fedora Linux 41 (Workstation Edition)"),
    ],
)
def test_parse_os_release_distros(raw: str, expected: str) -> None:
    assert parse_os_release(raw) == expected


def test_render_under_15_lines_and_no_env_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_cache()
    monkeypatch.setenv("SECRET_API_TOKEN", "super_secret_value_12345")
    os_rel = tmp_path / "os-release"
    os_rel.write_text(ARCH_OS_RELEASE, encoding="utf-8")

    fp = collect_fingerprint(cwd=tmp_path, os_release_path=os_rel)
    rendered = format_fingerprint(fp)
    lines = rendered.splitlines()
    assert len(lines) < 15
    assert "Arch Linux" in rendered
    assert str(tmp_path.resolve()) in rendered
    assert "super_secret_value_12345" not in rendered


def test_render_caches_for_60_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_cache()
    calls = 0

    def fake_collect() -> object:
        nonlocal calls
        calls += 1
        return collect_fingerprint()

    monkeypatch.setattr("dumbledore.env.fingerprint.collect_fingerprint", fake_collect)
    first = render()
    second = render()
    assert first == second
    assert calls == 1
