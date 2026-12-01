from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel

TARGET_MAX_CHARS = 2400
OVERLAP_LINES = 3

_MD_HEADING_RE = re.compile(r"^#{1,6}\s+")
_CODE_DEF_RE = re.compile(
    r"^(?:def |async def |class |function |export (?:default )?(?:function|class|const)|"
    r"fn |pub fn |struct |enum |impl |func |type )"
)

_MARKDOWN_EXTS = {".md", ".markdown"}
_CODE_EXTS = {
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".go",
    ".rs",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
}


class Chunk(BaseModel):
    path: str
    start_line: int
    end_line: int
    text: str


def _window_lines(
    path_str: str,
    lines: list[str],
    base_line: int,
    max_chars: int = TARGET_MAX_CHARS,
    overlap: int = OVERLAP_LINES,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    n = len(lines)
    idx = 0
    while idx < n:
        buf: list[str] = []
        chars = 0
        start = idx
        while idx < n:
            line = lines[idx]
            if buf and chars + len(line) + 1 > max_chars:
                break
            buf.append(line)
            chars += len(line) + 1
            idx += 1
        chunks.append(
            Chunk(
                path=path_str,
                start_line=base_line + start,
                end_line=base_line + idx - 1,
                text="\n".join(buf),
            )
        )
        if idx >= n:
            break
        idx = max(start + 1, idx - overlap)
    return chunks


def chunk_text(path: str | Path, text: str) -> list[Chunk]:
    if not text.strip():
        return []
    path_obj = Path(path)
    path_str = str(path_obj)
    ext = path_obj.suffix.lower()
    lines = text.splitlines()

    boundary_re: re.Pattern[str] | None = None
    if ext in _MARKDOWN_EXTS:
        boundary_re = _MD_HEADING_RE
    elif ext in _CODE_EXTS:
        boundary_re = _CODE_DEF_RE

    if boundary_re is None:
        return _window_lines(path_str, lines, base_line=1)

    sections: list[tuple[int, list[str]]] = []
    cur_start = 1
    cur_lines: list[str] = []

    for lineno, line in enumerate(lines, start=1):
        if cur_lines and boundary_re.match(line):
            sections.append((cur_start, cur_lines))
            cur_start = lineno
            cur_lines = [line]
        else:
            cur_lines.append(line)
    if cur_lines:
        sections.append((cur_start, cur_lines))

    chunks: list[Chunk] = []
    for sec_start, sec_lines in sections:
        sec_text = "\n".join(sec_lines)
        if len(sec_text) <= TARGET_MAX_CHARS:
            chunks.append(
                Chunk(
                    path=path_str,
                    start_line=sec_start,
                    end_line=sec_start + len(sec_lines) - 1,
                    text=sec_text,
                )
            )
        else:
            chunks.extend(_window_lines(path_str, sec_lines, base_line=sec_start))
    return chunks
