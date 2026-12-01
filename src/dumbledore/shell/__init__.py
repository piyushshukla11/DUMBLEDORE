from __future__ import annotations

from importlib import resources
from typing import Literal

ShellName = Literal["bash", "zsh", "fish"]


def get_hook_script(shell: ShellName) -> str:
    filename = f"dumbledore.{shell}"
    return (
        resources.files("dumbledore.shell")
        .joinpath(filename)
        .read_text(encoding="utf-8")
    )
