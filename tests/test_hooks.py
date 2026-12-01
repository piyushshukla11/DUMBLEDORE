from __future__ import annotations

import os
import shutil
import stat
import subprocess
import time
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


def test_real_bash_interactive_hook(tmp_path: Path) -> None:
    bash = shutil.which("bash")
    script_bin = shutil.which("script")
    if bash is None or script_bin is None:
        pytest.skip("bash or script not available")

    log_file = tmp_path / "hook_calls.log"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "dumbledore"
    stub.write_text(
        f'#!/bin/sh\necho "$*" >> {str(log_file)!r}\n',
        encoding="utf-8",
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)

    rc_file = tmp_path / "bashrc"
    rc_file.write_text(
        f'export PATH="{bin_dir}:$PATH"\n{get_hook_script("bash")}\n',
        encoding="utf-8",
    )

    commands = "echo hello_hook\n\nfalse\ndw false\nexit 0\n"
    proc = subprocess.run(
        [script_bin, "-qec", f"{bash} --noprofile --rcfile {rc_file} -i", "/dev/null"],
        input=commands,
        text=True,
        capture_output=True,
        timeout=10,
        env={**os.environ, "TERM": "xterm-256color"},
        check=False,
    )
    assert proc.returncode == 0

    # Wait briefly for backgrounded disowned hook calls to finish writing.
    deadline = time.monotonic() + 2.0
    lines: list[str] = []
    while time.monotonic() < deadline:
        if log_file.is_file():
            lines = [
                ln
                for ln in log_file.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            if len(lines) >= 3:
                break
        time.sleep(0.05)

    assert all("_dumbledore_precmd" not in ln for ln in lines)
    assert any("--cmd echo hello_hook --exit 0" in ln for ln in lines)
    assert any("--cmd false --exit 1" in ln for ln in lines)
    dw_lines = [
        ln for ln in lines if "--cmd false --exit 1" in ln and "--output-file" in ln
    ]
    assert len(dw_lines) == 1
