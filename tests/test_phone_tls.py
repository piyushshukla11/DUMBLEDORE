from __future__ import annotations

import datetime as dt
import ssl
import stat
from pathlib import Path

import pytest

pytest.importorskip("cryptography")

from dumbledore.phone.tls import ensure_identity, fingerprint_of


def test_creates_a_private_self_signed_identity(tmp_path: Path) -> None:
    ident = ensure_identity(tmp_path / "tls", ["192.168.1.20", "laptop.local"])
    assert stat.S_IMODE(ident.key_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(ident.key_path.parent.stat().st_mode) == 0o700
    assert len(ident.fingerprint.split(":")) == 32
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(
        ident.cert_path, ident.key_path
    )  # the pair is usable by a TLS server


def test_the_same_identity_is_reused(tmp_path: Path) -> None:
    first = ensure_identity(tmp_path, ["10.0.0.5"])
    second = ensure_identity(tmp_path, ["10.0.0.5"])
    assert first.fingerprint == second.fingerprint
    assert first.fingerprint == fingerprint_of(first.cert_path.read_bytes())


def test_a_new_host_name_gets_a_new_certificate(tmp_path: Path) -> None:
    first = ensure_identity(tmp_path, ["10.0.0.5"])
    second = ensure_identity(tmp_path, ["10.0.0.99"])
    assert first.fingerprint != second.fingerprint


def test_certificates_near_expiry_are_renewed(tmp_path: Path) -> None:
    first = ensure_identity(tmp_path, ["10.0.0.5"])
    later = dt.datetime.now(dt.UTC) + dt.timedelta(days=340)
    assert (
        ensure_identity(tmp_path, ["10.0.0.5"], now=later).fingerprint
        != first.fingerprint
    )


def test_fingerprint_matches_what_a_client_sees(tmp_path: Path) -> None:
    import hashlib

    ident = ensure_identity(tmp_path, ["127.0.0.1"])
    der = ssl.PEM_cert_to_DER_cert(ident.cert_path.read_text())
    expected = hashlib.sha256(der).hexdigest().upper()
    assert ident.fingerprint.replace(":", "") == expected
