from __future__ import annotations

import socket
from urllib.parse import urlencode

from dumbledore.agent.fit import fitted
from dumbledore.agent.loop import AgentResult, run_agent
from dumbledore.assembly import build_registry, memory_context
from dumbledore.config import Settings
from dumbledore.llm import LLMClient
from dumbledore.phone.api import build_app
from dumbledore.phone.jobs import Approve, JobManager, Runner
from dumbledore.phone.pairing import PhoneState
from dumbledore.phone.tls import Identity, ensure_identity
from dumbledore.store.action_log import ActionLog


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


def make_runner(settings: Settings, *, allow_actions: bool) -> Runner:
    async def runner(question: str, approve: Approve, on_event, on_plan) -> AgentResult:
        async with LLMClient(
            base_url=settings.base_url,
            model=settings.model,
            timeout=settings.timeout,
            temperature=settings.temperature,
            max_tokens=settings.max_reply_tokens,
        ) as client:
            registry, _ = build_registry(
                settings, client, restricted=True, allow_actions=allow_actions
            )
            return await run_agent(
                question,
                llm=fitted(client, settings.context_window),
                registry=registry,
                approve=approve,
                on_event=on_event,
                on_plan=on_plan,
                auto_run_safe=False,  # a phone request never skips a question
                memory=memory_context(settings, question),
                action_log=ActionLog(settings.data_dir),
                constrain=settings.constrain_tools,
            )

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
