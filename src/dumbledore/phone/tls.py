from __future__ import annotations

import datetime as dt
import hashlib
import ipaddress
import os
from dataclasses import dataclass
from pathlib import Path

CERT_DAYS = 365
RENEW_BEFORE_DAYS = 30


class TlsError(Exception):
    pass


@dataclass(frozen=True)
class Identity:
    cert_path: Path
    key_path: Path
    fingerprint: str  # SHA-256 of the certificate, upper-case hex pairs


def _import():
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID
    except ImportError as exc:
        raise TlsError(
            'The phone link needs extra packages: pip install "dumbledore[phone]"'
        ) from exc
    return x509, hashes, serialization, ec, NameOID


def fingerprint_of(cert_pem: bytes) -> str:
    x509, _, serialization, _, _ = _import()
    cert = x509.load_pem_x509_certificate(cert_pem)
    digest = (
        hashlib.sha256(cert.public_bytes(serialization.Encoding.DER))
        .hexdigest()
        .upper()
    )
    return ":".join(digest[i : i + 2] for i in range(0, len(digest), 2))


def _names(cert) -> set[str]:
    x509 = _import()[0]
    try:
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except x509.ExtensionNotFound:
        return set()
    return {str(v) for v in san.get_values_for_type(x509.DNSName)} | {
        str(v) for v in san.get_values_for_type(x509.IPAddress)
    }


def _write_private(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    os.chmod(path, 0o600)


def ensure_identity(
    folder: Path, hosts: list[str], *, now: dt.datetime | None = None
) -> Identity:
    """A self-signed certificate for this machine. The phone pins its fingerprint,
    so no outside certificate authority is involved. It is regenerated when the
    list of host names changes or it is close to expiring."""
    x509, hashes, serialization, ec, NameOID = _import()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    cert_path, key_path = folder / "server.crt", folder / "server.key"
    now = now or dt.datetime.now(dt.UTC)
    wanted = {h for h in hosts if h} | {"localhost"}

    if cert_path.is_file() and key_path.is_file():
        cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
        fresh = cert.not_valid_after_utc - now > dt.timedelta(days=RENEW_BEFORE_DAYS)
        if fresh and wanted <= _names(cert):
            return Identity(cert_path, key_path, fingerprint_of(cert_path.read_bytes()))

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name(
        [x509.NameAttribute(NameOID.COMMON_NAME, "Dumbledore on this computer")]
    )
    alt: list = []
    for host in sorted(wanted):
        try:
            alt.append(x509.IPAddress(ipaddress.ip_address(host)))
        except ValueError:
            alt.append(x509.DNSName(host))
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=CERT_DAYS))
        .add_extension(x509.SubjectAlternativeName(alt), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    _write_private(
        key_path,
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ),
    )
    pem = cert.public_bytes(serialization.Encoding.PEM)
    _write_private(cert_path, pem)
    return Identity(cert_path, key_path, fingerprint_of(pem))
