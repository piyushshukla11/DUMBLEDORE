from __future__ import annotations

import sqlite3
import stat
from pathlib import Path

import pytest

from dumbledore.phone.pairing import (
    CODE_ALPHABET,
    CODE_LENGTH,
    CODE_TTL,
    LOCKOUT,
    MAX_DEVICES,
    MAX_FAILURES,
    PairingError,
    PhoneState,
)


@pytest.fixture
def state(tmp_path: Path) -> PhoneState:
    return PhoneState(tmp_path / "data")


def test_files_are_private(state: PhoneState) -> None:
    assert stat.S_IMODE(state.db_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(state.folder.stat().st_mode) == 0o700


def test_code_shape(state: PhoneState) -> None:
    code = state.new_code()
    assert len(code) == CODE_LENGTH and set(code) <= set(CODE_ALPHABET)
    assert state.new_code() != code


def test_pairing_gives_a_token_that_authenticates(state: PhoneState) -> None:
    code = state.new_code(now=1000)
    device, token = state.redeem(code, "My Pixel", now=1001)
    assert device.name == "My Pixel" and len(token) >= 40
    assert state.authenticate(token, now=1002).id == device.id  # type: ignore[union-attr]
    assert state.authenticate(token + "x") is None
    assert state.authenticate("") is None and state.authenticate("a" * 500) is None


def test_codes_work_once_and_forgive_typing_style(state: PhoneState) -> None:
    code = state.new_code(now=0)
    pretty = f" {code[:5].lower()}-{code[5:]} "
    state.redeem(pretty, "a", now=1)
    with pytest.raises(PairingError):
        state.redeem(code, "b", now=2)


def test_codes_expire(state: PhoneState) -> None:
    code = state.new_code(now=0)
    with pytest.raises(PairingError, match="wrong or has expired"):
        state.redeem(code, "late", now=CODE_TTL + 1)


def test_a_new_code_replaces_the_old_one(state: PhoneState) -> None:
    first = state.new_code(now=0)
    second = state.new_code(now=1)
    with pytest.raises(PairingError):
        state.redeem(first, "x", now=2)
    state.redeem(second, "x", now=3)


def test_guessing_locks_pairing_and_burns_the_code(state: PhoneState) -> None:
    code = state.new_code(now=0)
    for _ in range(MAX_FAILURES):
        with pytest.raises(PairingError):
            state.redeem("WRONGWRONG", "x", now=1)
    with pytest.raises(PairingError, match="Too many wrong codes"):
        state.redeem(code, "x", now=2)  # even the right code is refused while locked
    with pytest.raises(PairingError, match="wrong or has expired"):
        state.redeem(code, "x", now=LOCKOUT + 10)  # and it was burned meanwhile
    state.redeem(state.new_code(now=LOCKOUT + 20), "x", now=LOCKOUT + 21)


def test_only_hashes_are_stored(state: PhoneState) -> None:
    code = state.new_code()
    _, token = state.redeem(code, "x")
    raw = state.db_path.read_bytes()
    assert token.encode() not in raw and code.encode() not in raw


def test_revoking_a_device(state: PhoneState) -> None:
    device, token = state.redeem(state.new_code(), "x")
    assert state.revoke(device.id) and not state.revoke(device.id)
    assert state.authenticate(token) is None
    assert [d.revoked for d in state.devices()] == [True]


def test_device_limit(state: PhoneState) -> None:
    for i in range(MAX_DEVICES):
        state.redeem(state.new_code(), f"d{i}")
    with pytest.raises(PairingError, match="Too many paired devices"):
        state.redeem(state.new_code(), "extra")
    state.revoke(1)
    state.redeem(state.new_code(), "extra")


def test_device_names_are_cleaned(state: PhoneState) -> None:
    device, _ = state.redeem(state.new_code(), "Bob\x1b[31m's\nphone" + "x" * 100)
    assert (
        "\x1b" not in device.name and "\n" not in device.name and len(device.name) <= 40
    )
    assert state.redeem(state.new_code(), "  ")[0].name == "phone"


def test_state_survives_reopening(tmp_path: Path) -> None:
    first = PhoneState(tmp_path)
    _, token = first.redeem(first.new_code(), "x")
    assert PhoneState(tmp_path).authenticate(token) is not None


def test_guard_table_cannot_be_duplicated(state: PhoneState) -> None:
    conn = sqlite3.connect(state.db_path)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO guard (id) VALUES (2)")
