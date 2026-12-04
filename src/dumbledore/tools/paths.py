from __future__ import annotations

import fnmatch
from collections.abc import Sequence
from pathlib import Path

DENIED_NAME_PATTERNS = (
    ".env",
    ".env.*",
    "id_rsa*",
    "id_ed25519*",
    "id_ecdsa*",
    "id_dsa*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    ".netrc",
    ".git-credentials",
    ".npmrc",
    ".pypirc",
    "credentials.json",
    "credentials*",
    "secrets.*",
    "secret.*",
    "*.kdbx",
    "*.keystore",
    "*.jks",
    ".pgpass",
    ".my.cnf",
    "*.tfstate",
    "*.tfstate.*",
    "*.tfvars",
    "kubeconfig",
    ".dockercfg",
    "*.ovpn",
    ".bash_history",
    ".zsh_history",
)

DENIED_DIR_NAMES = (
    ".ssh",
    ".gnupg",
    ".mozilla",
    "google-chrome",
    "chromium",
    "BraveSoftware",
)

DENIED_SUBPATHS = (
    (".aws", "credentials"),
    (".docker", "config.json"),
    (".kube", "config"),
)


class PathAccessError(Exception):
    pass


def expand_user(raw: str | Path) -> Path:
    """Path.expanduser(), but a name like ~nobody-here is left alone instead of
    raising, so odd input can never crash a tool or the safety checks."""
    path = Path(raw)
    try:
        return path.expanduser()
    except RuntimeError:
        return path


def is_sensitive_path(raw_path: str | Path) -> bool:
    expanded = expand_user(raw_path)
    try:
        resolved = expanded.resolve()
    except OSError:
        resolved = expanded

    return _matches_deny_list(expanded) or _matches_deny_list(resolved)


def _matches_deny_list(path: Path) -> bool:
    name = path.name
    if any(fnmatch.fnmatch(name, pattern) for pattern in DENIED_NAME_PATTERNS):
        return True

    parts = path.parts
    if any(part in DENIED_DIR_NAMES for part in parts):
        return True

    for idx, part in enumerate(parts[:-1]):
        for dir_name, file_name in DENIED_SUBPATHS:
            if part == dir_name and parts[idx + 1] == file_name:
                return True

    return False


def validate_path(raw_path: str | Path, allowed_roots: Sequence[Path]) -> Path:
    if not allowed_roots:
        raise PathAccessError(
            "No allowed folders configured (refusing to default to home or /). "
            "Run from a project folder or set DUMBLEDORE_ALLOWED_ROOTS."
        )

    expanded = expand_user(raw_path)
    resolved = expanded.resolve()

    resolved_roots = [expand_user(root).resolve() for root in allowed_roots]
    if not any(resolved.is_relative_to(root) for root in resolved_roots):
        raise PathAccessError(
            f"Path is outside allowed folders: {resolved}. For something in the "
            'current folder, use a relative path such as "." or "notes.txt".'
        )

    if _matches_deny_list(expanded) or _matches_deny_list(resolved):
        raise PathAccessError(f"Access denied to sensitive path: {resolved}")

    return resolved
