from __future__ import annotations

from pathlib import Path

import pytest

from dumbledore.tools.paths import PathAccessError, validate_path


def test_allowed_file_works(tmp_path: Path) -> None:
    target = tmp_path / "notes.txt"
    target.write_text("ok", encoding="utf-8")
    assert validate_path(target, [tmp_path]) == target.resolve()


def test_path_outside_root_rejected(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("nope", encoding="utf-8")

    with pytest.raises(PathAccessError, match="outside allowed folders"):
        validate_path(outside, [root])


def test_dotdot_traversal_rejected(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("nope", encoding="utf-8")

    traversal = root / ".." / "outside.txt"
    with pytest.raises(PathAccessError, match="outside allowed folders"):
        validate_path(traversal, [root])


def test_symlink_escaping_root_rejected(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("nope", encoding="utf-8")

    link = root / "escape.txt"
    link.symlink_to(outside)

    with pytest.raises(PathAccessError, match="outside allowed folders"):
        validate_path(link, [root])


@pytest.mark.parametrize(
    "rel_path",
    [
        ".env",
        ".env.local",
        "id_rsa",
        "id_ed25519.pub",
        "cert.pem",
        "private.key",
        ".ssh/config",
        ".gnupg/pubring.kbx",
        ".aws/credentials",
        ".netrc",
        ".git-credentials",
        "id_ecdsa",
        "id_dsa_legacy",
        "bundle.p12",
        "cert.pfx",
        ".npmrc",
        ".pypirc",
        ".docker/config.json",
        ".kube/config",
        "credentials.json",
        ".bash_history",
        ".zsh_history",
    ],
)
def test_denied_sensitive_paths_inside_root(tmp_path: Path, rel_path: str) -> None:
    target = tmp_path / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("secret", encoding="utf-8")

    with pytest.raises(PathAccessError, match="Access denied"):
        validate_path(target, [tmp_path])


def test_empty_allowed_roots_returns_clear_error(tmp_path: Path) -> None:
    target = tmp_path / "file.txt"
    target.write_text("hi", encoding="utf-8")

    with pytest.raises(PathAccessError, match="DUMBLEDORE_ALLOWED_ROOTS"):
        validate_path(target, [])
