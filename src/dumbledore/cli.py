from __future__ import annotations

import asyncio

import typer
from rich.console import Console

from dumbledore import __version__
from dumbledore.config import Settings, load_settings
from dumbledore.llm import (
    ChatMessage,
    LLMClient,
    LLMConnectionError,
    LLMError,
    LLMTimeoutError,
)

app = typer.Typer(
    name="dumbledore",
    help="Local-first AI assistant for developers.",
    no_args_is_help=True,
)


def _model_is_present(target: str, available: list[str]) -> bool:
    # Ollama tags untagged model names with :latest in /v1/models.
    return target in available or (
        ":" not in target and f"{target}:latest" in available
    )


def _make_client(settings: Settings) -> LLMClient:
    return LLMClient(
        base_url=settings.base_url,
        model=settings.model,
        timeout=settings.timeout,
    )


async def _run_ask(settings: Settings, question: str) -> str:
    async with _make_client(settings) as client:
        return await client.chat([ChatMessage(role="user", content=question)])


async def _run_doctor(settings: Settings) -> list[str]:
    async with _make_client(settings) as client:
        return await client.list_models()


@app.command()
def version() -> None:
    """Show the dumbledore version."""
    Console().print(f"dumbledore {__version__}")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question to send to the model."),
) -> None:
    """Ask the configured local model a question."""
    console = Console()
    settings = load_settings()
    try:
        answer = asyncio.run(_run_ask(settings, question))
    except LLMConnectionError:
        console.print(
            f"[red]Could not connect to Ollama at {settings.base_url}.[/red] "
            "Is Ollama running? Start it with: ollama serve"
        )
        raise typer.Exit(code=1) from None
    except LLMTimeoutError as exc:
        console.print(f"[red]Request timed out:[/red] {exc}")
        raise typer.Exit(code=1) from None
    except LLMError as exc:
        console.print(f"[red]Model request failed:[/red] {exc}")
        raise typer.Exit(code=1) from None

    console.print(answer)


@app.command()
def doctor() -> None:
    """Check that Ollama is reachable and the configured model is available."""
    console = Console()
    settings = load_settings()

    try:
        models = asyncio.run(_run_doctor(settings))
    except LLMConnectionError:
        console.print(
            f"[red]FAIL[/red]: Ollama is not reachable at {settings.base_url}. "
            "Start it with: ollama serve"
        )
        raise typer.Exit(code=1) from None
    except LLMTimeoutError:
        console.print(
            f"[red]FAIL[/red]: Timed out connecting to Ollama at {settings.base_url}."
        )
        raise typer.Exit(code=1) from None
    except LLMError as exc:
        console.print(f"[red]FAIL[/red]: Ollama returned an error: {exc}")
        raise typer.Exit(code=1) from None

    console.print(f"[green]OK[/green]: Ollama reachable at {settings.base_url}")

    if not _model_is_present(settings.model, models):
        console.print(
            f"[red]FAIL[/red]: Model '{settings.model}' is not installed. "
            f"Pull it with: ollama pull {settings.model}"
        )
        raise typer.Exit(code=1)

    console.print(f"[green]OK[/green]: Model '{settings.model}' is ready")
