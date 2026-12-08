from __future__ import annotations

from typing import Any

from dumbledore.agent.loop import ChatClient
from dumbledore.config import Settings
from dumbledore.desktop.control import ControlSession
from dumbledore.mcp.state import McpState
from dumbledore.mcp.tools import register_mcp
from dumbledore.plugins.loader import LoadReport, register_plugins
from dumbledore.plugins.state import PluginState
from dumbledore.tools.base import ToolRegistry
from dumbledore.tools.builtin import register_builtin_tools
from dumbledore.voice.session import voice_registry


def _vision_client(settings: Settings) -> Any:
    if not settings.screen_capture:
        return None
    from dumbledore.llm import LLMClient

    return LLMClient(
        base_url=settings.base_url,
        model=settings.vision_model,
        timeout=settings.timeout,
    )


def build_registry(
    settings: Settings,
    llm: ChatClient,
    *,
    restricted: bool = False,
    allow_actions: bool = False,
) -> tuple[ToolRegistry, LoadReport]:
    """Every tool the user has switched on, ready for one agent run.

    `restricted` is for requests that do not come from the terminal in front of
    the user (voice, phone): shell, desktop and plugin tools are left out unless
    `allow_actions` is set.
    """
    registry = register_builtin_tools(
        ToolRegistry(),
        allowed_roots=settings.allowed_roots,
        data_dir=settings.data_dir,
        llm=llm,  # type: ignore[arg-type]
        context_tokens=settings.context_tokens,
        screen_capture=settings.screen_capture,
        vision_model=settings.vision_model,
        test_command=settings.test_command,
        site_shortcuts=settings.site_shortcuts,
        trusted_sites=settings.trusted_sites,
        trusted_apps=settings.trusted_apps,
        vision_llm=_vision_client(settings),
        desktop_session=(
            ControlSession(
                settings.data_dir,
                max_actions=settings.desktop_max_actions,
                countdown=settings.desktop_countdown,
            )
            if settings.desktop_control
            else None
        ),
    )
    report = register_plugins(
        registry,
        settings.plugin_folder,
        PluginState(settings.data_dir),
        allowed_roots=settings.allowed_roots,
        data_dir=settings.data_dir,
    )
    problems = register_mcp(registry, McpState(settings.data_dir))
    report.problems.update({f"mcp:{k}": v for k, v in problems.items()})
    if restricted:
        registry = voice_registry(registry, allow_actions=allow_actions)
    return registry, report


def memory_context(settings: Settings, question: str) -> str | None:
    """Saved notes relevant to this question, or None when memory is off or empty."""
    if not settings.memory_enabled:
        return None
    from dumbledore.store.memory import MemoryStore

    return MemoryStore(settings.data_dir).context_for(question) or None
