from __future__ import annotations

import socket
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from dumbledore.agent.fastpath import FastPathLLM, match_fast_path
from dumbledore.agent.fit import fitted
from dumbledore.agent.loop import AgentResult, run_agent
from dumbledore.agent.overview import PrimedClient, overview_steps
from dumbledore.agent.router import FAST, FAST_MAX_STEPS, run_with_escalation
from dumbledore.assembly import build_registry, memory_context
from dumbledore.config import Settings
from dumbledore.llm import LLMClient
from dumbledore.phone.api import build_app
from dumbledore.phone.jobs import Approve, JobManager, Runner
from dumbledore.phone.pairing import PhoneState
from dumbledore.phone.tls import Identity, ensure_identity
from dumbledore.store.action_log import ActionLog
from dumbledore.tools.apps import installed_apps, spoken_names
from dumbledore.tools.web import known_sites


def detect_lan_address() -> str:
    """The address other devices on this network would use to reach us."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("10.255.255.255", 1))  # no packet is sent for a UDP connect
        return str(sock.getsockname()[0])
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def resolve_address(host: str, address: str | None) -> str:
    """What goes into the pairing link: the bind address, or the LAN address
    when listening on every interface."""
    if address:
        return address
    return detect_lan_address() if host in {"0.0.0.0", "::"} else host


def identity_for(settings: Settings, address: str) -> Identity:
    return ensure_identity(settings.data_dir / "phone" / "tls", [address, "127.0.0.1"])


def pairing_link(address: str, port: int, fingerprint: str, code: str) -> str:
    query = urlencode(
        {
            "host": address,
            "port": port,
            "fp": fingerprint.replace(":", ""),
            "code": code,
        }
    )
    return f"dumbledore://pair?{query}"


def _client(settings: Settings, *, fast: bool = False) -> LLMClient:
    return LLMClient(
        base_url=(fast and settings.fast_base_url) or settings.base_url,
        model=(fast and settings.fast_model) or settings.model,
        timeout=settings.timeout,
        temperature=settings.temperature,
        max_tokens=settings.max_reply_tokens,
    )


def make_runner(settings: Settings, *, allow_actions: bool) -> Runner:
    """A phone question takes the same shortcuts as one typed at the computer, with the
    restricted tools and with every approval sent to the phone."""

    async def runner(question: str, approve: Approve, on_event, on_plan) -> AgentResult:
        async def run(
            llm: Any,
            tools_client: Any,
            *,
            max_steps: int = 6,
            can_escalate: bool = False,
            handoff: str | None = None,
        ) -> AgentResult:
            registry, _ = build_registry(
                settings, tools_client, restricted=True, allow_actions=allow_actions
            )
            return await run_agent(
                question,
                llm=llm,
                registry=registry,
                approve=approve,
                on_event=on_event,
                on_plan=on_plan,
                auto_run_safe=False,  # a phone request never skips a question
                memory=memory_context(settings, question),
                action_log=ActionLog(settings.data_dir),
                constrain=settings.constrain_tools,
                max_steps=max_steps,
                can_escalate=can_escalate,
                handoff=handoff,
            )

        steps = None
        if settings.fast_paths:
            direct = match_fast_path(
                question,
                sites=known_sites(settings.site_shortcuts),
                apps=spoken_names(installed_apps()),
            )
            if direct is not None:
                return await run(FastPathLLM(direct), None, max_steps=3)
            steps = overview_steps(question, Path.cwd())

        async with _client(settings) as main:
            if steps:
                model = PrimedClient(fitted(main, settings.context_window), steps)
                return await run(model, main)
            if not settings.fast_model:
                return await run(fitted(main, settings.context_window), main)
            async with _client(settings, fast=True) as fast:

                async def attempt(tier: str, handoff: str | None) -> AgentResult:
                    client = fast if tier == FAST else main
                    return await run(
                        fitted(client, settings.context_window),
                        client,
                        max_steps=FAST_MAX_STEPS if tier == FAST else 6,
                        can_escalate=tier == FAST,
                        handoff=handoff,
                    )

                return await run_with_escalation(attempt)

    return runner


def make_app(settings: Settings, *, allow_actions: bool = False):
    phone = PhoneState(settings.data_dir)
    jobs = JobManager(make_runner(settings, allow_actions=allow_actions))
    return build_app(
        phone, jobs, settings.data_dir, model=settings.model, settings=settings
    )


def serve(
    settings: Settings, host: str, port: int, address: str, *, allow_actions: bool
) -> None:
    import uvicorn

    identity = identity_for(settings, address)
    uvicorn.run(
        make_app(settings, allow_actions=allow_actions),
        host=host,
        port=port,
        ssl_keyfile=str(identity.key_path),
        ssl_certfile=str(identity.cert_path),
        log_level="warning",
        server_header=False,
        date_header=False,
        # the phone polls, so there is nothing to keep open for long
        timeout_keep_alive=5,
    )
