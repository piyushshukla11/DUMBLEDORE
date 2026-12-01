from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from dumbledore.retrieval.indexer import MAX_INDEX_FILE_BYTES, index_directory
from dumbledore.retrieval.search import (
    parse_query_filters,
    sanitize_fts_query,
    search_index,
)
from dumbledore.retrieval.store import IndexStore


def _build_fixture_repo(root: Path) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {
        "auth.py": "def verify_jwt_token(token: str) -> bool:\n    return token.startswith('jwt_')\n",
        "billing.py": "def calculate_invoice_total(items: list[float]) -> float:\n    return sum(items)\n",
        "database.py": "def connect_postgres_pool(dsn: str) -> str:\n    return f'pool:{dsn}'\n",
        "cache.py": "def invalidate_redis_cache(key: str) -> None:\n    pass\n",
        "cli_parser.py": "def parse_subcommand_flags(argv: list[str]) -> dict:\n    return {}\n",
        "scheduler.py": "def schedule_cron_reminder(expr: str) -> None:\n    pass\n",
        "email_sender.py": "def send_smtp_notification(recipient: str) -> None:\n    pass\n",
        "metrics.py": "def record_latency_histogram(ms: float) -> None:\n    pass\n",
        "markdown_notes.md": "# Architecture Overview\n\nEvent bus handles async worker queues.\n",
        "deployment.md": "# Kubernetes Deployment\n\nUse helm upgrade for rolling restarts.\n",
        "troubleshooting.md": "# Troubleshooting\n\nCheck systemd journalctl logs for OOM killer.\n",
        "backup.md": "# Backup Policy\n\nNightly snapshots upload to object storage.\n",
        "testing_guide.md": "# Testing Guide\n\nRun pytest with mock transport for offline tests.\n",
        "security.md": "# Security Model\n\nDeterministic classifier blocks rm -rf on root.\n",
        "onboarding.md": "# Onboarding\n\nInstall Python 3.12 and Ollama locally.\n",
    }
    created: dict[str, Path] = {}
    for rel, content in files.items():
        p = root / rel
        p.write_text(content, encoding="utf-8")
        created[rel] = p

    # Sensitive, binary, large, and ignored files that must never be indexed.
    (root / ".env").write_text("SECRET=fake-token-123\n", encoding="utf-8")
    (root / "id_rsa").write_text("fake-key-material\n", encoding="utf-8")
    (root / "binary.dat").write_bytes(b"\x00\x01\x02binarydata")
    (root / "huge.txt").write_text("x" * (MAX_INDEX_FILE_BYTES + 10), encoding="utf-8")
    ignored = root / "node_modules"
    ignored.mkdir()
    (ignored / "pkg.js").write_text("function ignoredPkg() {}\n", encoding="utf-8")

    return created


def test_indexer_excludes_sensitive_binary_large_and_ignored(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _build_fixture_repo(repo)
    store = IndexStore(tmp_path / "index.db")
    try:
        stats = asyncio.run(index_directory(store, repo, allowed_roots=[tmp_path]))
        assert stats.indexed == 15
        indexed_names = {Path(p).name for p in store.list_files_under(str(repo.resolve()))}
        assert ".env" not in indexed_names
        assert "id_rsa" not in indexed_names
        assert "binary.dat" not in indexed_names
        assert "huge.txt" not in indexed_names
        assert "pkg.js" not in indexed_names
    finally:
        store.close()


def test_incremental_update_modify_delete_add(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    a = repo / "a.py"
    b = repo / "b.py"
    a.write_text("def alpha():\n    return 1\n", encoding="utf-8")
    b.write_text("def beta():\n    return 2\n", encoding="utf-8")

    store = IndexStore(tmp_path / "index.db")
    try:
        first = asyncio.run(index_directory(store, repo, allowed_roots=[tmp_path]))
        assert first.indexed == 2

        # Modify a, delete b, add c
        a.write_text("def alpha_updated():\n    return 10\n", encoding="utf-8")
        b.unlink()
        c = repo / "c.py"
        c.write_text("def gamma():\n    return 3\n", encoding="utf-8")

        second = asyncio.run(index_directory(store, repo, allowed_roots=[tmp_path]))
        assert second.indexed == 2
        assert second.removed == 1

        res = asyncio.run(search_index(store, "alpha_updated", limit=5))
        assert any(Path(r.path).name == "a.py" for r in res.results)
        res_b = asyncio.run(search_index(store, "beta", limit=5))
        assert not res_b.results
    finally:
        store.close()


def test_recall_at_5_keyword_benchmark(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _build_fixture_repo(repo)
    store = IndexStore(tmp_path / "index.db")
    queries = [
        ("verify jwt token", "auth.py"),
        ("calculate invoice total", "billing.py"),
        ("postgres pool connection", "database.py"),
        ("invalidate redis cache", "cache.py"),
        ("parse subcommand flags", "cli_parser.py"),
        ("schedule cron reminder", "scheduler.py"),
        ("smtp email notification", "email_sender.py"),
        ("latency histogram metrics", "metrics.py"),
        ("async worker queues event bus", "markdown_notes.md"),
        ("helm upgrade rolling restarts", "deployment.md"),
        ("journalctl OOM killer", "troubleshooting.md"),
        ("nightly snapshots object storage", "backup.md"),
        ("mock transport offline tests", "testing_guide.md"),
        ("deterministic classifier blocks", "security.md"),
        ("install Python Ollama locally", "onboarding.md"),
    ]
    try:
        asyncio.run(index_directory(store, repo, allowed_roots=[tmp_path]))
        hits = 0
        for query, expected in queries:
            resp = asyncio.run(search_index(store, query, limit=5))
            names = [Path(r.path).name for r in resp.results]
            if expected in names:
                hits += 1
        recall = hits / len(queries)
        assert recall >= 0.9, f"Recall@5 too low: {recall:.2f}"
    finally:
        store.close()


def test_hybrid_ranking_with_fake_embedder(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "alpha.txt").write_text("unrelated words here", encoding="utf-8")
    (repo / "beta.txt").write_text("completely different text", encoding="utf-8")

    async def fake_embed(texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] if "unrelated" in t else [0.0, 1.0] for t in texts]

    async def fake_query_embed(query: str) -> list[float]:
        _ = query
        return [1.0, 0.0]

    store = IndexStore(tmp_path / "index.db")
    try:
        asyncio.run(
            index_directory(store, repo, allowed_roots=[tmp_path], embedder=fake_embed)
        )
        resp = asyncio.run(
            search_index(store, "semantic concept", limit=5, embed_query=fake_query_embed)
        )
        assert resp.used_semantic is True
        assert resp.results
        assert Path(resp.results[0].path).name == "alpha.txt"
    finally:
        store.close()


@pytest.mark.parametrize(
    "bad_query",
    [
        'foo "bar',
        "foo AND OR NEAR *",
        "((unbalanced",
        "*** ???",
        "",
    ],
)
def test_fts_injection_does_not_raise(tmp_path: Path, bad_query: str) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "doc.txt").write_text("foo bar baz", encoding="utf-8")
    store = IndexStore(tmp_path / "index.db")
    try:
        asyncio.run(index_directory(store, repo, allowed_roots=[tmp_path]))
        sanitized = sanitize_fts_query(bad_query)
        assert isinstance(sanitized, str)
        resp = asyncio.run(search_index(store, bad_query, limit=5))
        assert isinstance(resp.results, list)
    finally:
        store.close()


def test_parse_query_filters() -> None:
    now = time.time()
    p1 = parse_query_filters("invoices pdf last week", now=now)
    assert p1.extension == ".pdf"
    assert p1.min_mtime is not None
    assert p1.keyword_query == "invoices"

    p2 = parse_query_filters("auth python files last 3 days", now=now)
    assert p2.extension == ".py"
    assert p2.min_mtime == pytest.approx(now - 3 * 86_400, abs=1.0)
    assert p2.keyword_query == "auth"

    p3 = parse_query_filters("notes markdown today", now=now)
    assert p3.extension == ".md"
    assert p3.min_mtime is not None
    assert p3.keyword_query == "notes"
