"""Starts the real server with real TLS on localhost and talks to it."""

from __future__ import annotations

import hashlib
import socket
import ssl
import threading
import time
from pathlib import Path

import httpx
import pytest

pytest.importorskip("uvicorn")
pytest.importorskip("cryptography")

import uvicorn

from dumbledore.config import Settings
from dumbledore.phone import server
from dumbledore.phone.pairing import PhoneState


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture
def live(tmp_path: Path):
    settings = Settings(data_dir=tmp_path / "data", allowed_roots=[tmp_path])
    identity = server.identity_for(settings, "127.0.0.1")
    port = free_port()
    config = uvicorn.Config(
        server.make_app(settings),
        host="127.0.0.1",
        port=port,
        ssl_keyfile=str(identity.key_path),
        ssl_certfile=str(identity.cert_path),
        log_level="error",
    )
    instance = uvicorn.Server(config)
    thread = threading.Thread(target=instance.run, daemon=True)
    thread.start()
    for _ in range(100):
        if instance.started:
            break
        time.sleep(0.05)
    assert instance.started
    yield settings, identity, port
    instance.should_exit = True
    thread.join(timeout=5)


def test_the_phone_can_pin_the_certificate_and_pair(live) -> None:
    settings, identity, port = live
    base = f"https://127.0.0.1:{port}"

    # A client that trusts exactly this certificate, as the phone app does.
    context = ssl.create_default_context(cafile=str(identity.cert_path))
    with httpx.Client(verify=context, base_url=base) as client:
        code = PhoneState(settings.data_dir).new_code()
        paired = client.post(
            "/v1/pair", json={"code": code, "device_name": "live test"}
        )
        assert paired.status_code == 200
        headers = {"Authorization": f"Bearer {paired.json()['token']}"}
        assert client.get("/v1/status", headers=headers).json()["device"] == "live test"

    # The fingerprint printed for pairing is the one the server really presents.
    pem = ssl.get_server_certificate(("127.0.0.1", port))
    der = ssl.PEM_cert_to_DER_cert(pem)
    assert hashlib.sha256(der).hexdigest().upper() == identity.fingerprint.replace(
        ":", ""
    )


def test_a_client_that_does_not_trust_the_certificate_is_refused(live) -> None:
    _, _, port = live
    with pytest.raises(httpx.ConnectError), httpx.Client(verify=True) as client:
        client.get(f"https://127.0.0.1:{port}/v1/status")


def test_plain_http_is_not_served(live) -> None:
    _, _, port = live
    with pytest.raises(httpx.HTTPError):
        httpx.get(f"http://127.0.0.1:{port}/v1/status", timeout=3)
