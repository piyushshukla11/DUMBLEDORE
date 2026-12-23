from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Self

from rich.console import Console

from dumbledore.config import Settings
from dumbledore.voice.session import SPOKEN_NOTE, spoken_request


def test_the_note_comes_after_the_words() -> None:
    asked = spoken_request("  open the browser ")
    assert asked.startswith("open the browser\n\n") and asked.endswith(SPOKEN_NOTE)


class Recorder:
    def __init__(self) -> None:
        self.sent: list[Any] = []

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def chat(self, messages, **_kw) -> str:
        self.sent.append(list(messages))
        return '{"answer": "Paris."}'

    async def list_models(self) -> list[str]:
        return []


def _content(message: Any) -> str:
    return message.content if hasattr(message, "content") else message["content"]


def test_the_note_does_not_change_the_cached_instructions(tmp_path: Path) -> None:
    """The model server reuses its work on the instructions only if they are identical."""
    from dumbledore import cli

    settings = Settings(data_dir=tmp_path, memory_enabled=False)
    plain, spoken = Recorder(), Recorder()
    console = Console(quiet=True)
    asyncio.run(
        cli._ask_with_client(settings, "capital of france", console, plain, voice=True)
    )
    asyncio.run(
        cli._ask_with_client(
            settings, spoken_request("capital of france"), console, spoken, voice=True
        )
    )
    assert _content(plain.sent[0][0]) == _content(spoken.sent[0][0])
    assert SPOKEN_NOTE in _content(spoken.sent[0][1])


def test_the_voice_handler_adds_the_note_only_for_the_model(
    tmp_path: Path, monkeypatch
) -> None:
    from dumbledore import cli

    asked: list[str] = []

    async def fake_ask(settings, question, console, client, **kw):
        asked.append(question)
        from dumbledore.agent.loop import AgentResult

        return AgentResult(ok=True, answer="done")

    class NullClient:
        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

    monkeypatch.setattr(cli, "_ask_with_client", fake_ask)
    monkeypatch.setattr(cli, "_make_client", lambda settings: NullClient())
    handler = cli._voice_handler(
        Settings(data_dir=tmp_path, fast_paths=False, voice_router=False),
        Console(quiet=True),
        False,
    )
    assert handler("what is the capital of france") == "done"
    assert asked and asked[0].endswith(SPOKEN_NOTE)
