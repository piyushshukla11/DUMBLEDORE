from __future__ import annotations

import re

_PRIVATE_KEY_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)
_INLINE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(Bearer\s+)[^\s'\"]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"), "[REDACTED]"),
    (re.compile(r"github_pat_\w+"), "[REDACTED]"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[REDACTED]"),
    (re.compile(r"sk-[A-Za-z0-9_-]{20,}"), "[REDACTED]"),
    (re.compile(r"xox[abprs]-[\w-]+"), "[REDACTED]"),
    (re.compile(r"(://[^:/@\s]{1,100}:)[^@\s]{1,1000}(@)"), r"\1[REDACTED]\2"),
    (
        re.compile(
            r"(\b[A-Z0-9_]{0,60}(?:SECRET|TOKEN|PASSWORD|PASSWD|KEY|CREDENTIAL)[A-Z0-9_]{0,60}=)[^\s'\"]+",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(
            r"((?:password|passwd|token|secret|api[_-]?key|access[_-]?key|authorization|credential)\s*[=:]\s*)(?!Bearer\b)[^\s'\"]+",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(
            r"(--?(?:password|passwd|token|secret|api[-_]?key)(?:=|\s+))[^\s'\"]+",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
    (re.compile(r"((?:--user|-u)\s+[^:\s'\"]+:)\S+"), r"\1[REDACTED]"),
    (re.compile(r"(?<!\S)(-p)[^\s-]+"), r"\1[REDACTED]"),
)


def has_private_key_block(text: str) -> bool:
    return bool(_PRIVATE_KEY_BLOCK_RE.search(text))


def redact_secrets(text: str) -> str:
    if not text:
        return ""
    cleaned = _PRIVATE_KEY_BLOCK_RE.sub("[REDACTED PRIVATE KEY]", text)
    for pattern, replacement in _INLINE_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned
