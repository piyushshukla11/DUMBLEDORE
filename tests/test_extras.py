from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from dumbledore.extras import EXTRAS, install_command, missing_packages

ROOT = Path(__file__).parent.parent


@pytest.mark.parametrize("extra", sorted(EXTRAS))
def test_the_advice_uses_this_python_and_names_the_packages(extra: str) -> None:
    command = install_command(extra)
    assert sys.executable in command and "dumbledore[" not in command
    assert command in missing_packages(extra)


@pytest.mark.parametrize("extra", sorted(EXTRAS))
def test_the_list_matches_the_project_file(extra: str) -> None:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    line = re.search(rf"^{extra} = \[(.*)\]", text, re.MULTILINE)
    assert line
    names = {re.split(r"[<>=]", item)[0] for item in re.findall(r'"([^"]+)"', line[1])}
    assert names == {re.split(r"[<>=]", item)[0] for item in EXTRAS[extra]}


def test_nothing_tells_people_to_install_the_name_from_pypi() -> None:
    # The name on PyPI is not ours.
    bad = re.compile(r"pip3? install [\"']?dumbledore(\[[a-z]+\])?[\"']?(?![\w\[ ]*@)")
    files = [ROOT / "README.md", *(ROOT / "src" / "dumbledore").rglob("*.py")]
    found = [
        f"{f.name}: {m[0]}"
        for f in files
        if f.name != "extras.py"
        for m in bad.finditer(f.read_text(encoding="utf-8"))
        if "Do not"
        not in f.read_text(encoding="utf-8")[max(0, m.start() - 20) : m.start()]
    ]
    assert found == []


def test_the_voice_advice_keeps_the_installable_wake_word_package() -> None:
    assert "'openwakeword<0.6'" in install_command("voice")
