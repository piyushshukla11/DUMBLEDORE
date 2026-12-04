"""Run a downloaded model with llama.cpp's `llama-server` (no Ollama needed)."""

from __future__ import annotations

import shutil
from pathlib import Path

DEFAULT_PORT = 8080
DEFAULT_CONTEXT = 8192
SERVER_NAMES = ("llama-server", "llama-server.exe")


class ServeError(Exception):
    pass


def find_server(which=shutil.which) -> str | None:
    for name in SERVER_NAMES:
        found = which(name)
        if found:
            return found
    return None


def build_command(
    server: str,
    model_path: Path,
    *,
    port: int = DEFAULT_PORT,
    context: int = DEFAULT_CONTEXT,
    threads: int | None = None,
) -> list[str]:
    """The command line. Always bound to this computer only (127.0.0.1)."""
    if not (1024 <= port <= 65535):
        raise ServeError("The port must be between 1024 and 65535.")
    if not (512 <= context <= 131072):
        raise ServeError("The context size must be between 512 and 131072.")
    cmd = [
        server,
        "-m",
        str(model_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        str(context),
    ]
    if threads:
        cmd += ["-t", str(threads)]
    return cmd


def settings_hint(model_path: Path, port: int, context: int = DEFAULT_CONTEXT) -> str:
    return (
        "Then point Dumbledore at it:\n"
        "  DUMBLEDORE_BACKEND=openai \\\n"
        f"  DUMBLEDORE_BASE_URL=http://127.0.0.1:{port}/v1 \\\n"
        f"  DUMBLEDORE_MODEL={model_path.stem} \\\n"
        f"  DUMBLEDORE_CONTEXT_TOKENS={max(500, context - 1500)} \\\n"
        f"  DUMBLEDORE_CONTEXT_WINDOW={context} \\\n"
        '  dumbledore ask "hello"'
    )
