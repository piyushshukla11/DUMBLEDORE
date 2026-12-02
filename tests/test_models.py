from __future__ import annotations

import hashlib
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from typer.testing import CliRunner

from dumbledore import cli
from dumbledore.config import Settings
from dumbledore.health import check_models
from dumbledore.models.catalog import CatalogError, load_catalog
from dumbledore.models.fetch import FetchError, fetch_model
from dumbledore.models.serve import ServeError, build_command, find_server

PAYLOAD = b"GGUF" + b"x" * 5000
GOOD = hashlib.sha256(PAYLOAD).hexdigest()


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Length", str(len(PAYLOAD)))
        self.end_headers()
        self.wfile.write(PAYLOAD)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def server() -> Iterator[str]:
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}/m.gguf"
    httpd.shutdown()


def test_fetch_keeps_a_file_whose_checksum_matches(server: str, tmp_path: Path) -> None:
    path = fetch_model(server, GOOD, tmp_path / "models", "tiny.gguf")
    assert path.read_bytes() == PAYLOAD
    assert not list((tmp_path / "models").glob(".*.part"))


def test_fetch_deletes_a_file_with_the_wrong_checksum(
    server: str, tmp_path: Path
) -> None:
    with pytest.raises(FetchError, match="SHA-256"):
        fetch_model(server, "0" * 64, tmp_path, "tiny.gguf")
    assert list(tmp_path.iterdir()) == []


def test_fetch_refuses_plain_http_to_other_hosts(tmp_path: Path) -> None:
    with pytest.raises(FetchError, match="https"):
        fetch_model("http://example.com/m.gguf", GOOD, tmp_path, "tiny.gguf")


@pytest.mark.parametrize(
    "name", ["../evil.gguf", "a/b.gguf", "model.bin", ".hidden", "", "a b.gguf"]
)
def test_fetch_refuses_unsafe_file_names(
    server: str, tmp_path: Path, name: str
) -> None:
    with pytest.raises(FetchError):
        fetch_model(server, GOOD, tmp_path, name)


def test_fetch_will_not_overwrite_without_force(server: str, tmp_path: Path) -> None:
    fetch_model(server, GOOD, tmp_path, "tiny.gguf")
    with pytest.raises(FetchError, match="already exists"):
        fetch_model(server, GOOD, tmp_path, "tiny.gguf")
    fetch_model(server, GOOD, tmp_path, "tiny.gguf", force=True)


def test_fetch_needs_a_valid_checksum(server: str, tmp_path: Path) -> None:
    with pytest.raises(FetchError, match="64 hex"):
        fetch_model(server, "abc", tmp_path, "tiny.gguf")


def test_the_shipped_catalog_is_valid() -> None:
    assert isinstance(load_catalog(), list)


def test_catalog_entries_are_validated() -> None:
    good = (
        '{"models":[{"name":"dumbledore-3b","file":"d.gguf","url":"https://x/d.gguf",'
        f'"sha256":"{GOOD}","size_bytes":10,"license":"Apache-2.0"}}]}}'
    )
    assert load_catalog(good)[0].name == "dumbledore-3b"
    with pytest.raises(CatalogError):
        load_catalog(good.replace(GOOD, "nothex"))
    with pytest.raises(CatalogError):
        load_catalog(good.replace('d.gguf","url', '../d.gguf","url'))


def test_serve_binds_to_this_computer_only() -> None:
    cmd = build_command("llama-server", Path("/m/x.gguf"), port=8081, context=2048)
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--port") + 1] == "8081"
    with pytest.raises(ServeError):
        build_command("llama-server", Path("/m/x.gguf"), port=80)
    with pytest.raises(ServeError):
        build_command("llama-server", Path("/m/x.gguf"), context=10)


def test_find_server_uses_the_path_lookup() -> None:
    assert find_server(
        lambda name: "/bin/llama-server" if name == "llama-server" else None
    )
    assert find_server(lambda name: None) is None


def test_model_hints_do_not_mention_ollama_for_other_backends() -> None:
    other = Settings(backend="openai")
    checks = check_models(other, [])
    assert all("ollama" not in c.hint.lower() for c in checks)
    assert any("ollama pull" in c.hint for c in check_models(Settings(), []))


def test_backend_setting_comes_from_the_environment(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("DUMBLEDORE_BACKEND", "openai")
    monkeypatch.setenv("DUMBLEDORE_CONFIG_FILE", str(tmp_path / "none.toml"))
    assert cli.load_settings().backend == "openai"


def test_model_cli_fetch_list_remove(server: str, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DUMBLEDORE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DUMBLEDORE_CONFIG_FILE", str(tmp_path / "none.toml"))
    runner = CliRunner()
    bad = runner.invoke(
        cli.app,
        ["model", "fetch", "--url", server, "--sha256", "1" * 64, "--file", "t.gguf"],
    )
    assert bad.exit_code == 1 and "SHA-256" in bad.output
    ok = runner.invoke(
        cli.app,
        ["model", "fetch", "--url", server, "--sha256", GOOD, "--file", "t.gguf"],
    )
    assert ok.exit_code == 0, ok.output
    assert "t.gguf" in runner.invoke(cli.app, ["model", "list"]).output
    assert runner.invoke(cli.app, ["model", "serve", "../x.gguf"]).exit_code == 1
    assert runner.invoke(cli.app, ["model", "remove", "t.gguf"]).exit_code == 0
    assert not (tmp_path / "models" / "t.gguf").exists()
