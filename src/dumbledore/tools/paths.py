from __future__ import annotations

import fnmatch
from collections.abc import Sequence
from pathlib import Path

_DENIED_NAME_PATTERNS = (
    ".env",
    ".env.*",
    "id_rsa*",
    "id_ed25519*",
    "*.pem",
    "*.key",
    ".netrc",
    ".git-credentials",
)

_DENIED_DIR_NAMES = (
    ".ssh",
    ".gnupg",
    ".mozilla",
    "google-chrome",
    "chromium",
    "BraveSoftware",
)


class PathAccessError(Exception):
    pass


def _is_denied(path: Path) -> bool:
    name = path.name
    if any(fnmatch.fnmatch(name, pattern) for pattern in _DENIED_NAME_PATTERNS):
        return True

    parts = path.parts
    if any(part in _DENIED_DIR_NAMES for part in parts):
        return True

    for idx, part in enumerate(parts[:-1]):
        if part == ".aws" and parts[idx + 1] == "credentials":
            return True

    return False


def validate_path(raw_path: str | Path, allowed_roots: Sequence[Path]) -> Path:
    expanded = Path(raw_path).expanduser()
    resolved = expanded.resolve()

    if not allowed_roots:
        raise PathAccessError(f"Path is outside allowed folders: {resolved}")

    resolved_roots = [root.expanduser().resolve() for root in allowed_roots]
    if not any(resolved.is_relative_to(root) for root in resolved_roots):
        raise PathAccessError(f"Path is outside allowed folders: {resolved}")

    if _is_denied(expanded) or _is_denied(resolved):
        raise PathAccessError(f"Access denied to sensitive path: {resolved}")

    return resolved
