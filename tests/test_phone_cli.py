from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

pytest.importorskip("starlette")
pytest.importorskip("cryptography")

from starlette.testclient import TestClient
from typer.testing import CliRunner

from dumbledore.cli import app
from dumbledore.config import Settings
from dumbledore.llm import LLMClient
from dumbledore.phone import server
from dumbledore.phone.pairing import PhoneState

runner = CliRunner()


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "proj"
    root.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setenv("DUMBLEDORE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DUMBLEDORE_ALLOWED_ROOTS", str(root))
    monkeypatch.setenv("DUMBLEDORE_CONFIG_FILE", str(tmp_path / "none.toml"))
    return tmp_path


def link_from(output: str) -> dict[str, str]:
    match = re.search(r"Link: (dumbledore://\S+)", output)
    assert match, output
    parsed = urlparse(match.group(1))
    assert parsed.scheme == "dumbledore" and parsed.netloc == "pair"
    return {k: v[0] for k, v in parse_qs(parsed.query).items()}


def test_resolve_address() -> None:
    assert server.resolve_address("127.0.0.1", None) == "127.0.0.1"
    assert server.resolve_address("0.0.0.0", "10.1.1.4") == "10.1.1.4"
    assert server.resolve_address("0.0.0.0", None)  # some detected address


def test_pairing_link_format() -> None:
    link = server.pairing_link("192.168.1.9", 8765, "AA:BB:CC", "ABCDEFGHJK")
    q = parse_qs(urlparse(link).query)
    assert q == {
        "host": ["192.168.1.9"],
        "port": ["8765"],
        "fp": ["AABBCC"],
        "code": ["ABCDEFGHJK"],
    }


def test_pair_shows_a_working_code_and_the_real_fingerprint(env: Path) -> None:
    res = runner.invoke(app, ["phone", "pair", "--address", "192.168.1.9"])
    assert res.exit_code == 0, res.stdout
    q = link_from(res.stdout)
    assert q["host"] == "192.168.1.9" and q["port"] == "8765"
    state = PhoneState(env / "data")
    device, token = state.redeem(q["code"], "test phone")
    assert device.name == "test phone" and token
    from dumbledore.phone.tls import fingerprint_of

    cert = (env / "data" / "phone" / "tls" / "server.crt").read_bytes()
    assert fingerprint_of(cert).replace(":", "") == q["fp"]


def test_a_new_pair_command_replaces_the_previous_code(env: Path) -> None:
    first = link_from(runner.invoke(app, ["phone", "pair"]).stdout)["code"]
    second = link_from(runner.invoke(app, ["phone", "pair"]).stdout)["code"]
    state = PhoneState(env / "data")
    from dumbledore.phone.pairing import PairingError

    with pytest.raises(PairingError):
        state.redeem(first, "x")
    state.redeem(second, "x")


def test_devices_and_revoke(env: Path) -> None:
    assert "No phones paired" in runner.invoke(app, ["phone", "devices"]).stdout
    state = PhoneState(env / "data")
    state.redeem(state.new_code(), "Pixel")
    listing = runner.invoke(app, ["phone", "devices"]).stdout
    assert "Pixel" in listing and "active" in listing and "never" in listing
    assert runner.invoke(app, ["phone", "revoke", "1"]).exit_code == 0
    assert "revoked" in runner.invoke(app, ["phone", "devices"]).stdout
    assert runner.invoke(app, ["phone", "revoke", "1"]).exit_code == 1


def test_serve_listens_privately_by_default_with_tls(env: Path, monkeypatch) -> None:
    import uvicorn

    seen: dict = {}
    monkeypatch.setattr(uvicorn, "run", lambda application, **kw: seen.update(kw))
    res = runner.invoke(app, ["phone", "serve"])
    assert res.exit_code == 0, res.stdout
    assert seen["host"] == "127.0.0.1" and seen["port"] == 8765
    assert Path(seen["ssl_certfile"]).is_file() and Path(seen["ssl_keyfile"]).is_file()
    assert seen["server_header"] is False


def test_serve_warns_when_opening_the_network(env: Path, monkeypatch) -> None:
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda application, **kw: None)
    res = runner.invoke(
        app, ["phone", "serve", "--host", "0.0.0.0", "--address", "10.0.0.7"]
    )
    assert "every network interface" in res.stdout and "10.0.0.7" in res.stdout


def test_missing_extra_is_explained(env: Path, monkeypatch) -> None:
    import dumbledore.phone

    monkeypatch.setitem(sys.modules, "dumbledore.phone.server", None)
    monkeypatch.delattr(dumbledore.phone, "server")
    res = runner.invoke(app, ["phone", "devices"])
    assert res.exit_code == 1 and "-m pip install starlette uvicorn" in res.stdout


def fake_ollama(monkeypatch, replies: list[dict], prompts: list[str]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        prompts.append(body["messages"][0]["content"])
        content = json.dumps(replies.pop(0))
        return httpx.Response(
            200, json={"choices": [{"message": {"content": content}}]}
        )

    real = LLMClient

    def make(base_url, model, timeout=60.0, **kw):
        return real(
            base_url, model, timeout=timeout, transport=httpx.MockTransport(handler)
        )

    monkeypatch.setattr(server, "LLMClient", make)


def test_a_phone_request_runs_the_real_agent_with_a_restricted_toolset(
    env: Path, monkeypatch
) -> None:
    prompts: list[str] = []
    fake_ollama(monkeypatch, [{"answer": "It is noon."}], prompts)
    settings = Settings(data_dir=env / "data", allowed_roots=[env / "proj"])
    api = server.make_app(settings)
    state = PhoneState(settings.data_dir)
    with TestClient(api) as client:
        token = client.post(
            "/v1/pair", json={"code": state.new_code(), "device_name": "p"}
        ).json()["token"]
        headers = {"Authorization": f"Bearer {token}"}
        job = client.post(
            "/v1/ask", json={"question": "time?"}, headers=headers
        ).json()["job_id"]
        for _ in range(100):
            view = client.get(f"/v1/jobs/{job}", headers=headers).json()
            if view["status"] != "running":
                break
            time.sleep(0.02)
        assert view["status"] == "done" and view["answer"] == "It is noon."
    assert '"name":"read_file"' in prompts[0]
    for hidden in ("run_command", "desktop_click", "look_at_screen"):
        assert f'"name":"{hidden}"' not in prompts[0]


def test_allow_actions_widens_the_toolset_but_not_the_approvals(
    env: Path, monkeypatch
) -> None:
    prompts: list[str] = []
    fake_ollama(monkeypatch, [{"answer": "ok"}], prompts)
    settings = Settings(data_dir=env / "data", allowed_roots=[env / "proj"])
    state = PhoneState(settings.data_dir)
    with TestClient(server.make_app(settings, allow_actions=True)) as client:
        token = client.post(
            "/v1/pair", json={"code": state.new_code(), "device_name": "p"}
        ).json()["token"]
        client.post(
            "/v1/ask",
            json={"question": "x"},
            headers={"Authorization": f"Bearer {token}"},
        )
        time.sleep(0.3)
    assert '"name":"run_command"' in prompts[0]
