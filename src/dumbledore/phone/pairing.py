from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

# No 0/O/1/I/L, so a code read off a screen is hard to mistype.
CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"
CODE_LENGTH = 10
CODE_TTL = 300.0
MAX_FAILURES = 5
LOCKOUT = 900.0
MAX_DEVICES = 10
MAX_NAME = 40

_SCHEMA = """
CREATE TABLE IF NOT EXISTS devices (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    token_hash TEXT NOT NULL UNIQUE,
    created_at REAL NOT NULL,
    last_seen REAL,
    revoked_at REAL
);
CREATE TABLE IF NOT EXISTS pairing (
    code_hash TEXT PRIMARY KEY,
    expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS guard (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    failures INTEGER NOT NULL DEFAULT 0,
    locked_until REAL NOT NULL DEFAULT 0
);
INSERT OR IGNORE INTO guard (id) VALUES (1);
"""


class PairingError(Exception):
    pass


@dataclass(frozen=True)
class Device:
    id: int
    name: str
    created_at: float
    last_seen: float | None
    revoked: bool


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _clean_name(name: str) -> str:
    cleaned = "".join(ch for ch in name if ch.isprintable()).strip()[:MAX_NAME]
    return cleaned or "phone"


class PhoneState:
    """Paired devices and one-time pairing codes. Only hashes are stored."""

    def __init__(self, data_dir: Path) -> None:
        folder = Path(data_dir) / "phone"
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(folder, 0o700)
        self.folder = folder
        self.db_path = folder / "phone.db"
        fd = os.open(self.db_path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        os.chmod(self.db_path, 0o600)
        with closing(self._connect()) as conn:
            conn.executescript(_SCHEMA)
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    # --- pairing -----------------------------------------------------------

    def new_code(self, *, now: float | None = None) -> str:
        """Create a one-time code. Older unused codes stop working."""
        now = time.time() if now is None else now
        code = "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))
        with closing(self._connect()) as conn:
            conn.execute("DELETE FROM pairing")
            conn.execute(
                "INSERT INTO pairing (code_hash, expires_at) VALUES (?, ?)",
                (_hash(code), now + CODE_TTL),
            )
        return code

    def redeem(
        self, code: str, device_name: str, *, now: float | None = None
    ) -> tuple[Device, str]:
        """Swap a valid code for a long-lived device token (shown once)."""
        now = time.time() if now is None else now
        normalized = code.strip().upper().replace("-", "").replace(" ", "")
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                failures, locked_until = conn.execute(
                    "SELECT failures, locked_until FROM guard WHERE id = 1"
                ).fetchone()
                if locked_until > now:
                    conn.execute("COMMIT")
                    raise PairingError("Too many wrong codes. Try again later.")
                row = conn.execute(
                    "SELECT code_hash, expires_at FROM pairing"
                ).fetchone()
                good = (
                    row is not None
                    and row["expires_at"] > now
                    and hmac.compare_digest(row["code_hash"], _hash(normalized))
                )
                if not good:
                    failures += 1
                    lock = now + LOCKOUT if failures >= MAX_FAILURES else 0
                    if lock:
                        failures = 0
                        conn.execute(
                            "DELETE FROM pairing"
                        )  # a guessed-at code is burned
                    conn.execute(
                        "UPDATE guard SET failures = ?, locked_until = ? WHERE id = 1",
                        (failures, lock),
                    )
                    conn.execute("COMMIT")
                    raise PairingError("That code is wrong or has expired.")
                active = conn.execute(
                    "SELECT COUNT(*) FROM devices WHERE revoked_at IS NULL"
                ).fetchone()[0]
                if active >= MAX_DEVICES:
                    conn.execute("COMMIT")
                    raise PairingError("Too many paired devices. Revoke one first.")
                token = secrets.token_urlsafe(32)
                cur = conn.execute(
                    "INSERT INTO devices (name, token_hash, created_at) VALUES (?,?,?)",
                    (_clean_name(device_name), _hash(token), now),
                )
                conn.execute("DELETE FROM pairing")  # single use
                conn.execute("UPDATE guard SET failures = 0 WHERE id = 1")
                conn.execute("COMMIT")
            except PairingError:
                raise
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            device = Device(
                int(cur.lastrowid or 0), _clean_name(device_name), now, None, False
            )
            return device, token

    # --- devices -----------------------------------------------------------

    def authenticate(self, token: str, *, now: float | None = None) -> Device | None:
        if not token or len(token) > 200:
            return None
        now = time.time() if now is None else now
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM devices WHERE token_hash = ? AND revoked_at IS NULL",
                (_hash(token),),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE devices SET last_seen = ? WHERE id = ?", (now, row["id"])
            )
        return Device(row["id"], row["name"], row["created_at"], now, False)

    def devices(self) -> list[Device]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM devices ORDER BY id").fetchall()
        return [
            Device(
                r["id"],
                r["name"],
                r["created_at"],
                r["last_seen"],
                r["revoked_at"] is not None,
            )
            for r in rows
        ]

    def revoke(self, device_id: int, *, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        with closing(self._connect()) as conn:
            cur = conn.execute(
                "UPDATE devices SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL",
                (now, device_id),
            )
            return cur.rowcount == 1
