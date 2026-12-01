from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from dumbledore.cli import app
from dumbledore.config import Settings
from dumbledore.env.history import load_history
from dumbledore.shell import get_hook_script

runner = CliRunner()


@pytest.mark.parametrize("shell", ["bash", "zsh", "fish"])
def test_hook_print_outputs_snippet(shell: str) -> None:
    result = runner.invoke(app, ["hook", "print", shell])
    assert result.exit_code == 0
    assert "dumbledore hook record" in result.stdout
    assert "dw" in result.stdout


def test_bash_hook_syntax() -> None:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash not available")
    script = get_hook_script("bash")
    proc = subprocess.run(
        [bash, "-n"],
        input=script,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_hook_record_writes_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "dumbledore.cli.load_settings",
        lambda: Settings(data_dir=tmp_path),
    )
    out_file = tmp_path / "out.txt"
    out_file.write_text("boom", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "hook",
            "record",
            "--cmd",
            "pytest",
            "--exit",
            "1",
            "--cwd",
            str(tmp_path),
            "--output-file",
            str(out_file),
        ],
    )
    assert result.exit_code == 0
    entries = load_history(tmp_path)
    assert len(entries) == 1
    assert entries[0].command == "pytest"
    assert entries[0].exit_code == 1
    assert entries[0].output == "boom"
