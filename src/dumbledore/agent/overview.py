""" "What does this project do?": read the obvious files first, then let the model answer.

Small models tend to list the folder and guess. For this one question the right files are
known in advance, so the first steps are played through the normal agent loop (same
permission rules, path checks and action log) and only then is the model asked.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

from dumbledore.agent.fastpath import plain_words

# Kept small: a 3B model served with a 4096 token window has little room after the
# tool list, and text that does not fit is silently dropped by the server.
README_BYTES = 2500
MANIFEST_BYTES = 600
MAP_CHARS = 1500
README_NAMES = ("README.md", "README.rst", "README.txt", "README")
MANIFESTS = ("pyproject.toml", "package.json", "Cargo.toml", "go.mod")

_THING = r"(?:project|repo|repository|codebase|code base)"
_ASKS = re.compile(
    rf"(?:(?:tell me )?what (?:does|is) this {_THING}(?: do| about| for)?"
    rf"|(?:tell me )?what this {_THING} (?:does|is(?: about| for)?)"
    rf"|(?:give me |show me )?(?:an |a quick )?overview(?: of (?:this|the) {_THING})?"
    rf"|(?:explain|describe|summari[sz]e) (?:this|the) {_THING}(?: to me)?"
    rf"|(?:tell me about|what(?:'s| is) in) this {_THING})",
    re.IGNORECASE,
)

Step = dict[str, Any]


def overview_steps(request: str, folder: Path) -> list[Step] | None:
    """The reads that should come before the model's first turn, or None."""
    text = " ".join(plain_words(request).split())
    if not _ASKS.fullmatch(text):
        return None

    def read(name: str, limit: int) -> Step:
        return {"tool": "read_file", "args": {"path": name, "max_bytes": limit}}

    steps: list[Step] = []
    readme = next((n for n in README_NAMES if (folder / n).is_file()), None)
    if readme:
        steps.append(read(readme, README_BYTES))
    manifest = next((n for n in MANIFESTS if (folder / n).is_file()), None)
    if manifest:
        steps.append(read(manifest, MANIFEST_BYTES))
    if not readme:
        steps.append({"tool": "list_dir", "args": {"path": "."}})
        steps.append(
            {"tool": "repo_map", "args": {"path": ".", "max_chars": MAP_CHARS}}
        )
    return steps


class PrimedClient:
    """Plays the given steps as the first replies, then hands over to the real model."""

    def __init__(self, client: Any, steps: Sequence[Step]) -> None:
        self._client = client
        self._waiting = [json.dumps(s) for s in steps]

    async def chat(self, messages: Sequence[Any], **kwargs: Any) -> str:
        if self._waiting:
            return self._waiting.pop(0)
        return await self._client.chat(messages, **kwargs)

    async def chat_stream(
        self, messages: Sequence[Any], **kwargs: Any
    ) -> AsyncIterator[str]:
        if self._waiting:
            yield self._waiting.pop(0)
            return
        async for piece in self._client.chat_stream(messages, **kwargs):
            yield piece

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)
