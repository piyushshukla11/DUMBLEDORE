from __future__ import annotations

import os
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _no_local_setup(monkeypatch: pytest.MonkeyPatch, tmp_path_factory) -> None:
    """Tests see the defaults, not the machine they run on.

    Without this, a DUMBLEDORE_MODEL in the shell, the user's own config file, or a
    model server running on this machine changed what tests saw: four tests failed on
    a laptop with Ollama running and a different model set. Tests that need any of
    these set them themselves.
    """
    for name in list(os.environ):
        if name.startswith("DUMBLEDORE_"):
            monkeypatch.delenv(name)
    config: Path = tmp_path_factory.mktemp("config") / "config.toml"
    # Port 9 (discard) has nothing listening: a test that forgot to fake the model
    # fails fast instead of asking a real one. A test with its own config file or
    # DUMBLEDORE_BASE_URL still wins.
    config.write_text('base_url = "http://127.0.0.1:9/v1"\n', encoding="utf-8")
    monkeypatch.setenv("DUMBLEDORE_CONFIG_FILE", str(config))
