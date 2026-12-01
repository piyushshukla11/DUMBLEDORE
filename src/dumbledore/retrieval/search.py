from __future__ import annotations

import math
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from dumbledore.retrieval.store import IndexStore, unpack_embedding
from dumbledore.safety.redaction import redact_secrets
from dumbledore.tools.paths import is_sensitive_path

DEFAULT_EMBED_MODEL = "nomic-embed-text"
RRF_K = 60

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_LAST_N_DAYS_RE = re.compile(r"\blast\s+(\d+)\s+days?\b", re.IGNORECASE)
_TIME_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"\btoday\b", re.IGNORECASE), 1),
    (re.compile(r"\byesterday\b", re.IGNORECASE), 2),
    (re.compile(r"\blast\s+week\b", re.IGNORECASE), 7),
    (re.compile(r"\blast\s+month\b", re.IGNORECASE), 30),
)
_EXT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bpython\s+files?\b", re.IGNORECASE), ".py"),
    (re.compile(r"\bmarkdown\s+files?\b", re.IGNORECASE), ".md"),
    (re.compile(r"\bmarkdown\b", re.IGNORECASE), ".md"),
    (re.compile(r"\bpdf\s+files?\b", re.IGNORECASE), ".pdf"),
    (re.compile(r"\bpdf\b", re.IGNORECASE), ".pdf"),
)

QueryEmbedder = Callable[[str], Awaitable[list[float] | None]]


class ParsedQuery(BaseModel):
    keyword_query: str
    min_mtime: float | None = None
    extension: str | None = None


class SearchResult(BaseModel):
    path: str
    start_line: int
    end_line: int
    snippet: str
    score: float


class SearchResponse(BaseModel):
    results: list[SearchResult] = Field(default_factory=list)
    used_semantic: bool = False


def parse_query_filters(query: str, *, now: float | None = None) -> ParsedQuery:
    current = time.time() if now is None else now
    cleaned = query
    min_mtime: float | None = None
    extension: str | None = None

    n_days_match = _LAST_N_DAYS_RE.search(cleaned)
    if n_days_match:
        days = int(n_days_match.group(1))
        min_mtime = current - days * 86_400
        cleaned = _LAST_N_DAYS_RE.sub(" ", cleaned)
    else:
        for pattern, days in _TIME_PATTERNS:
            if pattern.search(cleaned):
                min_mtime = current - days * 86_400
                cleaned = pattern.sub(" ", cleaned)
                break

    for pattern, ext in _EXT_PATTERNS:
        if pattern.search(cleaned):
            extension = ext
            cleaned = pattern.sub(" ", cleaned)
            break

    keyword_query = " ".join(cleaned.split())
    return ParsedQuery(
        keyword_query=keyword_query,
        min_mtime=min_mtime,
        extension=extension,
    )


def sanitize_fts_query(query: str) -> str:
    tokens = _TOKEN_RE.findall(query)
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens)


def cosine_similarity(a: list[float], b: Any) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


async def ollama_embed_texts(
    texts: list[str],
    *,
    base_url: str,
    model: str = DEFAULT_EMBED_MODEL,
    timeout: float = 10.0,
) -> list[list[float]] | None:
    if not texts:
        return []
    url = f"{base_url.rstrip('/')}/embeddings"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, json={"model": model, "input": texts})
            resp.raise_for_status()
            data = resp.json()
    except (httpx.HTTPError, ValueError):
        return None

    items = data.get("data") if isinstance(data, dict) else None
    if not isinstance(items, list) or len(items) != len(texts):
        return None
    vectors: list[list[float]] = []
    for item in items:
        emb = item.get("embedding") if isinstance(item, dict) else None
        if not isinstance(emb, list):
            return None
        vectors.append([float(v) for v in emb])
    return vectors


def _make_snippet(text: str, max_chars: int = 240) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3] + "..."


def _is_path_allowed(
    raw_path: str,
    allowed_roots: Sequence[Path] | None,
) -> bool:
    if is_sensitive_path(raw_path):
        return False
    if allowed_roots is None:
        return True
    if not allowed_roots:
        return False
    try:
        resolved = Path(raw_path).expanduser().resolve()
    except OSError:
        return False
    resolved_roots = [r.expanduser().resolve() for r in allowed_roots]
    return any(resolved.is_relative_to(root) for root in resolved_roots)


async def search_index(
    store: IndexStore,
    query: str,
    *,
    limit: int = 5,
    embed_query: QueryEmbedder | None = None,
    allowed_roots: Sequence[Path] | None = None,
) -> SearchResponse:
    parsed = parse_query_filters(query)
    fts_query = sanitize_fts_query(parsed.keyword_query)

    bm25_rows = store.search_bm25(
        fts_query,
        limit=max(limit * 4, 20),
        min_mtime=parsed.min_mtime,
        extension=parsed.extension,
    )

    semantic_rows: list[tuple[int, str, int, int, str, float]] = []
    used_semantic = False
    if embed_query is not None:
        q_vec = await embed_query(parsed.keyword_query or query)
        if q_vec is not None:
            stored = store.iter_embeddings(
                min_mtime=parsed.min_mtime,
                extension=parsed.extension,
            )
            if stored:
                used_semantic = True
                scored: list[tuple[int, str, int, int, str, float]] = []
                for cid, path, start_line, end_line, text, blob in stored:
                    sim = cosine_similarity(q_vec, unpack_embedding(blob))
                    if sim > 0.0:
                        scored.append((cid, path, start_line, end_line, text, sim))
                scored.sort(key=lambda item: item[5], reverse=True)
                semantic_rows = scored[: max(limit * 4, 20)]

    rrf_scores: dict[int, float] = {}
    meta: dict[int, tuple[str, int, int, str]] = {}

    for rank, (cid, path, start_line, end_line, text, _) in enumerate(
        bm25_rows, start=1
    ):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
        meta[cid] = (path, start_line, end_line, text)

    for rank, (cid, path, start_line, end_line, text, _) in enumerate(
        semantic_rows, start=1
    ):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
        meta[cid] = (path, start_line, end_line, text)

    ranked_ids = [
        cid
        for cid in sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)
        if _is_path_allowed(meta[cid][0], allowed_roots)
    ][:limit]
    results = [
        SearchResult(
            path=meta[cid][0],
            start_line=meta[cid][1],
            end_line=meta[cid][2],
            snippet=_make_snippet(redact_secrets(meta[cid][3])),
            score=rrf_scores[cid],
        )
        for cid in ranked_ids
    ]
    return SearchResponse(results=results, used_semantic=used_semantic)
