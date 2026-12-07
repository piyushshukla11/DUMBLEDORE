from __future__ import annotations

import re

_END_RE = re.compile(r"(?<=[.!?])\s+|\n+")
MIN_CHARS = 24
# Longer than this with no full stop: say it anyway at a comma, so speech starts soon.
MAX_CHARS = 220


class SentenceChunker:
    """Turns text that arrives in small pieces into sentences ready to be spoken.

    Code blocks are held back until they close, so half of one is never read out.
    """

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, piece: str) -> list[str]:
        self._buffer += piece
        return self._take(final=False)

    def flush(self) -> list[str]:
        return self._take(final=True)

    def _take(self, *, final: bool) -> list[str]:
        out: list[str] = []
        while True:
            fence = self._buffer.find("```")
            inside = self._buffer.count("```") % 2 == 1 and not final
            # Inside a code block only the text before it can be spoken.
            cut = self._cut(final, self._buffer[:fence] if inside else None)
            if cut is None:
                break
            sentence, self._buffer = self._buffer[:cut], self._buffer[cut:]
            sentence = sentence.strip()
            if sentence:
                out.append(sentence)
        if final:
            rest = self._buffer.strip()
            self._buffer = ""
            if rest:
                out.append(rest)
        return out

    def _cut(self, final: bool, before_code: str | None = None) -> int | None:
        text = self._buffer if before_code is None else before_code
        for match in _END_RE.finditer(text):
            end = match.end()
            # A short fragment ("e.g.", "Dr.") is joined to what follows it.
            if end >= MIN_CHARS and (end < len(text) or final or before_code):
                return end
        if before_code is not None:
            return None
        if len(self._buffer) > MAX_CHARS:
            comma = self._buffer.rfind(", ", 0, MAX_CHARS)
            if comma >= MIN_CHARS:
                return comma + 2
        return None
