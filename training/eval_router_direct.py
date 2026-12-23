"""Score a model on the held-out spoken tasks with plain transformers, without Ollama.

    python training/eval_router_direct.py ~/.cache/dumbledore-train/tuned/merged --short
    python training/eval_router_direct.py Qwen/Qwen2.5-0.5B-Instruct

The same prompt, argument checks and name repairs as training/eval_router.py, but the
reply is not held to the JSON schema as Ollama does at run time: a model has to write a
valid tool call on its own. That separates "did training work" from "did the export
work". Greedy decoding, on the processor; needs training/requirements.txt.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from eval_router import by_kind, earlier, passed
from router_cases import CASES, REAL_CASES


def main() -> None:  # pragma: no cover - needs the training packages
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", help="a model folder or a Hugging Face name")
    parser.add_argument("--short", action="store_true", help="the short prompt")
    parser.add_argument("--misses", action="store_true", help="print each miss")
    parser.add_argument(
        "--real", action="store_true", help="the owner's real requests and follow-ups"
    )
    a = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from dumbledore.agent.fastpath import FastPath, FastPathLLM
    from dumbledore.assembly import build_registry
    from dumbledore.config import Settings
    from dumbledore.tools.apps import installed_apps, spoken_names
    from dumbledore.tools.web import known_sites
    from dumbledore.voice import brain

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
    settings = Settings(data_dir=Path(tempfile.mkdtemp()), screen_capture=True)
    registry, _ = build_registry(
        settings,
        FastPathLLM(FastPath("git_status", {})),
        restricted=True,
        allow_actions=True,
    )
    allowed = registry.filtered(lambda t: t.name in brain.TASK_TOOLS)
    system = (brain.short_task_system if a.short else brain.task_system)(allowed)
    apps, sites, home = (
        spoken_names(installed_apps()),
        known_sites({}),
        str(Path.home()),
    )

    rows = []
    for case in REAL_CASES if a.real else CASES:
        messages = [
            {"role": "system", "content": system},
            *({"role": m.role, "content": m.content} for m in earlier(case, home)),
            {"role": "user", "content": case.said},
        ]
        ids = tok.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=120, do_sample=False)
        text = tok.decode(
            out[0][ids["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()
        got = None
        try:
            step = json.loads(text)
            if isinstance(step.get("ask"), str):
                got = step["ask"]
            else:
                tool = allowed.get(step["tool"])
                args = tool.args_model.model_validate(step.get("args") or {})
                got = brain.repair(FastPath(tool.name, args.model_dump()), apps, sites)
        except (ValueError, KeyError, TypeError, AttributeError):
            got = None  # not a valid tool call
        rows.append((case, passed(case, got, home), 0.0, text))

    right = sum(ok for _, ok, _, _ in rows)
    prompt = "short" if a.short else "full"
    print(f"{a.model} ({prompt} prompt, no schema): {right}/{len(rows)} right")
    kinds = ", ".join(f"{k} {r}/{t}" for k, (r, t) in by_kind(rows).items())
    print(f"  by kind (worst first): {kinds}")
    nonsense = sum(1 for c, ok, _, _ in rows if c.tool == "ask" and not ok)
    print(f"  acted on nonsense: {nonsense}")
    if a.misses:
        for case, ok, _, text in rows:
            if not ok:
                print(f"  miss: {case.said!r} wanted {case.tool}, got {text[:120]}")


if __name__ == "__main__":
    main()
