"""Show the model's answer while it is still being written.

The model replies with JSON such as {"answer": "..."}. Showing that raw would be noise, so
this picks the text of the answer out of the pieces as they arrive. It only ever shows text
from an answer step: a tool call or a plan is never shown half-built.
"""

from __future__ import annotations

import re

_HEAD = re.compile(r'\s*\{\s*"answer"\s*:\s*"')
_SIMPLE = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}


class AnswerStreamer:
    def __init__(self) -> None:
        self._buf = ""
        self._started = False
        self.finished = False  # the closing quote of the answer was seen
        self._off = False  # this reply is not an answer step
        self._pending = ""  # an escape sequence cut in half by a chunk boundary
        self._high: str | None = None  # a high surrogate waiting for its pair

    def feed(self, piece: str) -> str:
        """Add a piece of the reply; returns the new answer text to show (maybe empty)."""
        if self._off or self.finished:
            return ""
        if not self._started:
            self._buf += piece
            match = _HEAD.match(self._buf)
            if not match:
                if len(self._buf.strip()) >= 12 or not self._could_still_match():
                    self._off = True
                return ""
            self._started = True
            piece, self._buf = self._buf[match.end() :], ""
        return self._decode(piece)

    def _could_still_match(self) -> bool:
        text = self._buf.lstrip()
        probe = '{"answer":"'
        compact = re.sub(r"\s+", "", text)
        return probe.startswith(compact[: len(probe)]) if compact else True

    def _decode(self, piece: str) -> str:
        out: list[str] = []
        text = self._pending + piece
        self._pending = ""
        i = 0
        while i < len(text):
            ch = text[i]
            if ch == '"':
                self.finished = True
                break
            if ch != "\\":
                out.append(self._flush_high() + ch)
                i += 1
                continue
            if i + 1 >= len(text):
                self._pending = text[i:]
                break
            kind = text[i + 1]
            if kind == "u":
                if i + 6 > len(text):
                    self._pending = text[i:]
                    break
                try:
                    code = int(text[i + 2 : i + 6], 16)
                except ValueError:
                    code = 0xFFFD
                i += 6
                if 0xD800 <= code < 0xDC00:
                    out.append(self._flush_high())
                    self._high = chr(code)
                elif 0xDC00 <= code < 0xE000 and self._high:
                    pair = (
                        0x10000 + ((ord(self._high) - 0xD800) << 10) + (code - 0xDC00)
                    )
                    self._high = None
                    out.append(chr(pair))
                else:
                    out.append(
                        self._flush_high() + chr(code)
                        if code < 0xD800 or code >= 0xE000
                        else self._flush_high() + "�"
                    )
                continue
            out.append(self._flush_high() + _SIMPLE.get(kind, kind))
            i += 2
        return "".join(out)

    def _flush_high(self) -> str:
        if self._high is None:
            return ""
        self._high = None
        return "�"
