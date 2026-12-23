"""Score a model on the held-out spoken tasks, through the real router code.

    python training/eval_router.py qwen2.5:0.5b qwen2.5:3b dumbledore-brain

Each request goes through voice/brain.pick_tool exactly as `voice listen` sends it: the
same prompt, the same one-tool-call JSON schema, the same name repairs. Nothing is run:
only the chosen call is checked against training/router_cases.py.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from router_cases import CASES, REAL_CASES, Case, history


def by_kind(rows) -> dict[str, tuple[int, int]]:
    """Right and total for each expected tool, worst first, to see where a model is weak."""
    kinds: dict[str, list[int]] = {}
    for case, ok, *_ in rows:
        right_total = kinds.setdefault(case.tool, [0, 0])
        right_total[0] += int(ok)
        right_total[1] += 1
    return dict(
        sorted(
            ((k, (r, t)) for k, (r, t) in kinds.items()),
            key=lambda kv: kv[1][0] / kv[1][1],
        )
    )


def passed(case: Case, got, home: str) -> bool:
    if case.tool == "ask":
        return isinstance(got, str)
    if got is None or isinstance(got, str) or got.tool != case.tool:
        return False
    for arg, words in case.want.items():
        value = str(got.args.get(arg) or "").lower()
        if not all(w.replace("~", home).lower() in value for w in words):
            return False
    return True


def earlier(case: Case, home: str) -> list:
    """The case's earlier turns as chat messages, with "~" as this computer's home."""
    from dumbledore.llm import ChatMessage

    return [
        ChatMessage(role=m["role"], content=m["content"].replace("~/", home + "/"))
        for m in history(case.before)
    ]


async def score(
    model: str, base_url: str, short: bool = False, cases: list[Case] = CASES
) -> dict:
    from dumbledore.agent.fastpath import FastPath, FastPathLLM
    from dumbledore.assembly import build_registry
    from dumbledore.config import Settings
    from dumbledore.llm import LLMClient
    from dumbledore.tools.apps import installed_apps, spoken_names
    from dumbledore.tools.web import known_sites
    from dumbledore.voice import brain

    home = str(Path.home())
    settings = Settings(data_dir=Path(tempfile.mkdtemp()), screen_capture=True)
    registry, _ = build_registry(
        settings,
        FastPathLLM(FastPath("git_status", {})),
        restricted=True,
        allow_actions=True,
    )
    apps, sites = spoken_names(installed_apps()), known_sites({})
    rows = []
    async with LLMClient(base_url=base_url, model=model, timeout=120) as client:
        client.max_tokens = 400
        await brain.pick_tool(
            client, "open youtube", registry, apps=apps, sites=sites, short=short
        )
        for case in cases:
            start = time.monotonic()
            got = await brain.pick_tool(
                client,
                case.said,
                registry,
                earlier(case, home),
                apps=apps,
                sites=sites,
                short=short,
            )
            took = time.monotonic() - start
            shown = got if isinstance(got, str) or got is None else {got.tool: got.args}
            rows.append((case, passed(case, got, home), took, shown))
    right = sum(ok for _, ok, _, _ in rows)
    return {
        "model": model,
        "right": right,
        "total": len(rows),
        "median_s": round(statistics.median(t for _, _, t, _ in rows), 2),
        "worst_s": round(max(t for _, _, t, _ in rows), 2),
        "by_kind": by_kind(rows),
        # Acting on words that make no sense is the failure that matters most.
        "acted_on_nonsense": sum(
            1 for c, ok, _, _ in rows if c.tool == "ask" and not ok
        ),
        "misses": [
            {"said": c.said, "want": c.tool, "got": str(g)[:160]}
            for c, ok, _, g in rows
            if not ok
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--json", action="store_true", help="print the misses too")
    parser.add_argument("--short", action="store_true", help="the short prompt")
    parser.add_argument(
        "--real", action="store_true", help="the owner's real requests and follow-ups"
    )
    a = parser.parse_args()
    for model in a.models:
        cases = REAL_CASES if a.real else CASES
        result = asyncio.run(score(model, a.base_url, a.short, cases))
        print(
            f"{model}{' (short prompt)' if a.short else ''}: "
            f"{result['right']}/{result['total']} right, "
            f"median {result['median_s']} s, worst {result['worst_s']} s"
        )
        kinds = ", ".join(f"{k} {r}/{t}" for k, (r, t) in result["by_kind"].items())
        print(f"  by kind (worst first): {kinds}")
        print(f"  acted on nonsense: {result['acted_on_nonsense']}")
        if a.json:
            print(json.dumps(result["misses"], indent=1))


if __name__ == "__main__":
    main()
