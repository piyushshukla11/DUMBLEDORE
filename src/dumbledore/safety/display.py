from __future__ import annotations

import re

from rich.markup import escape

# Everything below space except newline and tab, plus DEL and the C1 range.
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
# Characters that reorder or hide text: bidi overrides and zero-width characters.
_INVISIBLE_RE = re.compile(
    "[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]"
)


def _visible(match: re.Match[str]) -> str:
    return f"\\x{ord(match.group()):02x}"


def clean(text: str) -> str:
    """Make untrusted text safe to show: control codes and hidden characters
    become visible escapes, so nothing can redraw or hide part of the screen."""
    text = _CONTROL_RE.sub(_visible, text)
    return _INVISIBLE_RE.sub(lambda m: f"\\u{ord(m.group()):04x}", text)


def markup_safe(text: object) -> str:
    """Clean text and neutralise Rich markup, for use inside styled strings."""
    return escape(clean(str(text)))
