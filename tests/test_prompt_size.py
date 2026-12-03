from __future__ import annotations

import json
from pathlib import Path

from dumbledore.agent.loop import build_system_prompt, compact_tools_json
from dumbledore.assembly import build_registry
from dumbledore.config import Settings
from dumbledore.health import model_is_present
from dumbledore.models.serve import settings_hint


def test_the_tool_list_is_compact_and_keeps_what_the_model_needs(
    tmp_path: Path,
) -> None:
    registry, _ = build_registry(Settings(data_dir=tmp_path), None)
    full = json.dumps(registry.schemas(), indent=2)
    compact = compact_tools_json(registry.schemas())
    assert len(compact) < len(full) * 0.6
    tools = json.loads(compact)
    assert {t["name"] for t in tools} == {t["name"] for t in registry.schemas()}
    read_file = next(t for t in tools if t["name"] == "read_file")
    assert "path" in read_file["parameters"]["properties"]
    assert "path" in read_file["parameters"]["required"]
    assert "title" not in read_file["parameters"]
    assert "minLength" not in json.dumps(tools)


def test_an_argument_called_title_is_not_dropped() -> None:
    schemas = [
        {
            "name": "t",
            "parameters": {
                "title": "Args",
                "properties": {"title": {"type": "string", "title": "Title"}},
            },
        }
    ]
    out = json.loads(compact_tools_json(schemas))[0]["parameters"]
    assert "title" in out["properties"] and "title" not in out
    assert "title" not in out["properties"]["title"]


def test_the_system_prompt_stays_small(tmp_path: Path) -> None:
    registry, _ = build_registry(Settings(data_dir=tmp_path), None)
    prompt = build_system_prompt(registry)
    # About 1,500 tokens of tools. If this grows a lot, small local models slow down.
    assert len(prompt) < 9000


def test_llama_server_lists_the_model_by_file_path() -> None:
    listed = ["/home/me/.local/share/dumbledore/models/tiny-q4.gguf"]
    assert model_is_present("tiny-q4.gguf", listed)
    assert model_is_present("tiny-q4", listed)
    assert not model_is_present("other.gguf", listed)
    assert model_is_present("qwen2.5:7b", ["qwen2.5:7b"])
    assert model_is_present("qwen2.5", ["qwen2.5:latest"])


def test_the_serve_hint_sets_a_context_that_fits_the_server() -> None:
    hint = settings_hint(Path("/m/x.gguf"), 8081, 8192)
    assert "DUMBLEDORE_CONTEXT_TOKENS=6692" in hint


def test_the_start_of_the_prompt_is_the_same_whatever_the_question_or_notes(
    tmp_path: Path, monkeypatch
) -> None:
    # A local server reuses its work on the shared start of consecutive prompts. The tool
    # list is most of the prompt, so it must come before anything that varies.
    registry, _ = build_registry(Settings(data_dir=tmp_path), None)
    a = build_system_prompt(registry, "- likes tabs")
    b = build_system_prompt(registry, "- deploys on friday\n- uses ruff")
    c = build_system_prompt(registry, None)
    shared = a.index("System facts:")
    assert a[:shared] == b[:shared] == c[:shared]
    assert a.index("Available tools:") < shared
    assert len(a[:shared]) > 0.8 * len(c)


def test_the_machine_facts_and_notes_come_after_the_tools(tmp_path: Path) -> None:
    registry, _ = build_registry(Settings(data_dir=tmp_path), None)
    text = build_system_prompt(registry, "- a note", can_escalate=True)
    order = [
        text.index(m) for m in ("Available tools:", "System facts:", "<saved_notes>")
    ]
    assert order == sorted(order)
    assert '"escalate"' in text[: text.index("Available tools:")]
