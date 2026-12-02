from __future__ import annotations

import subprocess
import sys

HEAVY = ["httpx", "dateparser", "dumbledore.agent.loop", "dumbledore.assembly"]


def test_importing_the_cli_does_not_load_the_heavy_modules() -> None:
    # Keeps `dumbledore --help` and the small commands quick: the model client,
    # the agent loop and the date parser are only loaded by commands that use them.
    code = (
        f"import sys, dumbledore.cli;print([m for m in {HEAVY!r} if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert out == "[]"
