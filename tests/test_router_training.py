from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import pytest

from dumbledore.agent.fastpath import FastPath, FastPathLLM
from dumbledore.assembly import build_registry
from dumbledore.config import Settings
from dumbledore.voice import brain

TRAINING = Path(__file__).parent.parent / "training"


def load(name: str):
    sys.path.insert(0, str(TRAINING))
    spec = importlib.util.spec_from_file_location(name, TRAINING / f"{name}.py")
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


@pytest.fixture(scope="module")
def registry():
    settings = Settings(data_dir=Path(tempfile.mkdtemp()), screen_capture=True)
    reg, _ = build_registry(
        settings,
        FastPathLLM(FastPath("git_status", {})),
        restricted=True,
        allow_actions=True,
    )
    return reg.filtered(lambda t: t.name in brain.TASK_TOOLS)


@pytest.fixture(scope="module")
def data(registry):
    gen = load("make_router_data")
    tools = json.dumps(registry.schemas())
    return gen, gen.make(400, 3, tools)


def test_short_prompt_lists_every_task_tool_with_its_arguments(registry) -> None:
    text = brain.short_task_system(registry, Path("/home/kim"))
    assert "Home is /home/kim" in text and "/home/kim/Documents" in text
    for name in brain.TASK_TOOLS:
        assert f"\n{name}(" in text
    assert "write_file(path, content, overwrite?)" in text
    assert len(text) < len(brain.task_system(registry, Path("/home/kim"))) / 3


def test_every_training_reply_is_a_valid_call(registry, data) -> None:
    _, examples = data
    for e in examples:
        reply = json.loads(e["messages"][-1]["content"])
        if "ask" in reply:
            assert reply["ask"].strip()
            continue
        tool = registry.get(reply["tool"])
        assert tool is not None, reply
        tool.args_model.model_validate(reply["args"])


def test_paths_use_the_home_in_the_prompt(data) -> None:
    _, examples = data
    homes = set()
    for e in examples:
        system, reply = (
            e["messages"][0]["content"],
            json.loads(e["messages"][-1]["content"]),
        )
        home = system.split("Home is ", 1)[1].split(";", 1)[0]
        homes.add(home)
        for key in ("path", "src", "dst"):
            if key in reply.get("args", {}):
                assert reply["args"][key].startswith(home + "/"), (home, reply)
    assert len(homes) >= 5  # so the model learns to copy the home, not remember one


def test_no_test_request_is_in_the_training_data(data) -> None:
    gen, examples = data
    assert gen.check_no_overlap(examples) == []
    kinds = {e["kind"] for e in examples}
    assert kinds == {m.__name__ for m in gen.MAKERS} | {"follow_up"}


def test_the_training_script_reads_router_data(tmp_path: Path, data, capsys) -> None:
    _, examples = data
    train = tmp_path / "r.jsonl"
    train.write_text(
        "\n".join(json.dumps({"messages": e["messages"]}) for e in examples)
    )
    script = load("finetune")
    assert script.main(["--router", "--train", str(train), "--dry-run"]) == 0
    assert '"examples": 400' in capsys.readouterr().out
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "u"},
                    {"role": "assistant", "content": '{"answer": "hi"}'},
                ]
            }
        )
    )
    assert script.main(["--router", "--train", str(bad), "--dry-run"]) == 1


def test_eval_scoring() -> None:
    ev = load("eval_router")
    case = ev.Case("make a file", "write_file", {"path": ["~/Documents/", "plan"]})
    good = FastPath("write_file", {"path": "/home/x/Documents/Plan.txt", "content": ""})
    assert ev.passed(case, good, "/home/x")
    assert not ev.passed(
        case, FastPath("write_file", {"path": "/tmp/plan.txt"}), "/home/x"
    )
    assert not ev.passed(
        case, FastPath("read_file", {"path": "/home/x/Documents/plan"}), "/home/x"
    )
    assert not ev.passed(case, "What file?", "/home/x")
    assert ev.passed(ev.Case("nonsense", "ask"), "What did you mean?", "/home/x")
    assert not ev.passed(ev.Case("nonsense", "ask"), good, "/home/x")


def test_eval_breaks_the_score_down_by_kind() -> None:
    ev = load("eval_router")
    rows = [
        (ev.Case("a", "open_app"), True, 0.1, None),
        (ev.Case("b", "open_app"), False, 0.1, None),
        (ev.Case("c", "ask"), True, 0.1, None),
        (ev.Case("d", "list_dir"), False, 0.1, None),
    ]
    kinds = ev.by_kind(rows)
    assert kinds == {"list_dir": (0, 1), "open_app": (1, 2), "ask": (1, 1)}
    assert next(iter(kinds)) == "list_dir"  # worst first


def test_router_settings(monkeypatch) -> None:
    assert Settings().router_prompt == "full" and Settings().router_model is None
    assert Settings(router_prompt="short").router_prompt == "short"
    assert Settings(router_model="").router_model is None
    with pytest.raises(ValueError):
        Settings(router_prompt="tiny")


def test_tasks_use_the_router_model_and_questions_the_brain(
    monkeypatch, tmp_path
) -> None:
    from dumbledore import cli

    settings = Settings(
        data_dir=tmp_path, brain_model="qwen2.5:3b", router_model="dumbledore-brain"
    )
    assert cli._make_brain_client(settings).model == "qwen2.5:3b"
    assert cli._make_router_client(settings).model == "dumbledore-brain"
    plain = Settings(data_dir=tmp_path, brain_model="qwen2.5:3b")
    assert cli._make_router_client(plain).model == "qwen2.5:3b"


def test_follow_ups_carry_earlier_turns_in_the_live_memory_format(registry) -> None:
    from dumbledore.agent.loop import ToolCallEvent
    from dumbledore.tools.base import Risk, ToolResult
    from dumbledore.voice.memory import Conversation

    gen = load("make_router_data")
    examples = gen.make(600, 5, json.dumps(registry.schemas()))
    follow = [e for e in examples if e["kind"] == "follow_up"]
    assert len(follow) > 100
    for e in follow:
        roles = [m["role"] for m in e["messages"]]
        assert roles[0] == "system" and roles[-2:] == ["user", "assistant"]
        assert len(roles) > 3
    # The same shape the voice conversation memory sends at run time.
    live = Conversation()
    live.add(
        "make a text file called notes",
        "I saved it.",
        [
            ToolCallEvent(
                tool="write_file",
                args={"path": "/home/a/Documents/notes.txt", "content": ""},
                risk=Risk.WRITE,
                decision="ask",
                approved=True,
                result=ToolResult(ok=True, output="Wrote /home/a/Documents/notes.txt"),
            )
        ],
    )
    made = gen._turn(
        "make a text file called notes",
        "I saved it.",
        "write_file",
        {"path": "/home/a/Documents/notes.txt", "content": ""},
        "Wrote /home/a/Documents/notes.txt",
    )
    assert [m.role for m in live.messages()] == [m["role"] for m in made]
    assert [m.content for m in live.messages()] == [m["content"] for m in made]


def test_unclear_requests_ask(registry) -> None:
    gen = load("make_router_data")
    examples = gen.make(600, 9, json.dumps(registry.schemas()))
    unclear = [e for e in examples if e["kind"] == "unclear"]
    assert unclear
    for e in unclear:
        assert "ask" in json.loads(e["messages"][-1]["content"])


def test_only_the_final_reply_is_learned() -> None:
    script = load("finetune")
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "make a file called a"},
        {"role": "assistant", "content": '{"answer": "I saved it."}'},
        {"role": "user", "content": "read it"},
        {"role": "assistant", "content": '{"tool": "read_file"}'},
    ]

    def render(msgs, gen):
        text = "".join(f"<{m['role']}>{m['content']}</>" for m in msgs)
        return text + ("<assistant>" if gen else "")

    ids, labels = script.encode_last_reply(
        messages, render, lambda t: [ord(c) for c in t]
    )
    learned = "".join(chr(c) for c in labels if c != -100)
    assert learned == '{"tool": "read_file"}</>'
    assert len(ids) == len(labels)


def test_router_reader_accepts_earlier_turns_and_rejects_bad_order(tmp_path) -> None:
    script = load("finetune")
    good = tmp_path / "g.jsonl"
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": '{"answer": "b"}'},
        {"role": "user", "content": "c"},
        {"role": "assistant", "content": '{"tool": "list_dir", "args": {}}'},
    ]
    good.write_text(json.dumps({"messages": msgs}))
    assert len(script.read_router_jsonl(good)) == 1
    bad = tmp_path / "b.jsonl"
    bad.write_text(json.dumps({"messages": [msgs[0], msgs[2], msgs[1], msgs[4]]}))
    with pytest.raises(ValueError):
        script.read_router_jsonl(bad)


@pytest.mark.parametrize(
    ("path", "asks"),
    [
        ("/h/Documents/some_name.txt", True),
        ("/h/Documents/filename.txt", True),
        ("/h/Documents/<name>.txt", True),
        ("/h/Documents/untitled.txt", True),
        ("/h/Documents/double.txt", False),
        ("/h/Documents/name_list.txt", False),
    ],
)
def test_a_made_up_file_name_becomes_a_question(path: str, asks: bool) -> None:
    got = brain.repair(FastPath("write_file", {"path": path, "content": ""}))
    assert isinstance(got, str) == asks


def test_real_cases_history_uses_the_home() -> None:
    ev = load("eval_router")
    case = next(c for c in ev.REAL_CASES if c.before)
    messages = ev.earlier(case, "/home/kim")
    assert messages[0].role == "user"
    assert all("~/" not in m.content for m in messages)
    assert any("/home/kim/" in m.content for m in messages)


@pytest.mark.parametrize(
    ("path", "fixed"),
    [
        ("/h/Desktop(errands.txt)", "/h/Desktop/errands.txt"),
        ("/h/Downloads (links.txt)", "/h/Downloads/links.txt"),
        ("/h/Documents/notes (old).txt", "/h/Documents/notes (old).txt"),
        ("/h/Documents/plan.txt", "/h/Documents/plan.txt"),
        ("/h/Documents/report (old)", "/h/Documents/report (old)"),
    ],
)
def test_a_file_name_glued_to_its_folder_is_split(path: str, fixed: str) -> None:
    got = brain.repair(FastPath("write_file", {"path": path, "content": ""}))
    assert got.args["path"] == fixed
