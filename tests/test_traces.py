from __future__ import annotations

import asyncio
import getpass
import importlib.util
import json
import stat
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from dumbledore import cli
from dumbledore.agent.loop import AgentResult, run_agent
from dumbledore.cli import app
from dumbledore.llm import ChatMessage, LLMClient
from dumbledore.tools.base import ToolRegistry
from dumbledore.tools.builtin import register_builtin_tools
from dumbledore.traces.dataset import (
    build_examples,
    dedupe,
    encode_for_training,
    is_auto_good,
    merge_adjacent,
    read_jsonl,
    select_traces,
    split,
    stats,
    validate_example,
    write_jsonl,
)
from dumbledore.traces.gold import gold_examples
from dumbledore.traces.recorder import Trace, TraceRecorder, anonymize, scrub_prompt

runner = CliRunner()
SYSTEM = "You are Dumbledore.\nSystem facts:\nOS: Arch\nCWD: /home/someone/secret-project\nGit: feature-x (dirty: yes)\nAvailable tools:\n[]"
ANSWER = json.dumps({"answer": "It is noon."})
CALL = json.dumps({"tool": "list_dir", "args": {"path": "."}})


def messages(*roles_and_text: tuple[str, str]) -> list[dict[str, str]]:
    return [{"role": r, "content": c} for r, c in roles_and_text]


GOOD = messages(
    ("system", SYSTEM),
    ("user", "what files?"),
    ("assistant", CALL),
    ("user", "<tool_output>a.txt</tool_output>"),
    ("assistant", ANSWER),
)


def trace(**kw) -> Trace:
    base = {
        "id": 1,
        "ts": 0.0,
        "prompt": SYSTEM,
        "turns": GOOD[1:],
        "outcome": "ok",
        "steps": 2,
        "denied": 0,
        "tool_errors": 0,
        "rating": None,
    }
    return Trace(**{**base, **kw})


# ---- recording --------------------------------------------------------------------


def test_anonymize_removes_the_person() -> None:
    home = str(Path.home())
    text = anonymize(f"open {home}/work/app.py as {getpass.getuser()} please")
    assert (
        home not in text and getpass.getuser() not in text and "~/work/app.py" in text
    )


def test_the_prompt_keeps_its_shape_but_not_this_machine() -> None:
    text = scrub_prompt(SYSTEM)
    assert "CWD: ~/project" in text and "Git: main (dirty: no)" in text
    assert (
        "secret-project" not in text and "feature-x" not in text and "OS: Arch" in text
    )


def recorded(tmp_path: Path) -> TraceRecorder:
    return TraceRecorder(tmp_path / "data")


def fake_result(**kw) -> AgentResult:
    return AgentResult(**{"ok": True, "answer": "done", "steps": 2, **kw})


def transcript(question: str = "what files?") -> list[ChatMessage]:
    return [
        ChatMessage(role="system", content=SYSTEM),
        ChatMessage(role="user", content=question),
        ChatMessage(role="assistant", content=ANSWER),
    ]


def test_recording_is_private_and_scrubbed(tmp_path: Path) -> None:
    secret = "ghp_" + "a" * 30
    rec = recorded(tmp_path)
    assert stat.S_IMODE(rec.db_path.stat().st_mode) == 0o600
    rec.record(
        f"use token {secret} in {Path.home()}/x",
        transcript(f"use token {secret} in {Path.home()}/x"),
        fake_result(),
    )
    raw = rec.db_path.read_bytes()
    assert secret.encode() not in raw and str(Path.home()).encode() not in raw
    stored = rec.list()[0]
    assert stored.turns[0]["content"].startswith("use token [REDACTED] in ~/x")
    assert stored.prompt.count("CWD: ~/project") == 1


def test_outcomes_and_counts(tmp_path: Path) -> None:
    rec = recorded(tmp_path)
    rec.record("q", transcript(), fake_result(partial=True))
    rec.record("q2", transcript("q2"), fake_result(ok=False, error="x"))
    outcomes = {t.outcome for t in rec.list()}
    assert outcomes == {"partial", "error"} and rec.count() == 2
    assert (
        rec.record("q", [], fake_result()) is None
    )  # nothing to record without a system prompt


def test_the_prompt_is_stored_once_and_ratings_stick(tmp_path: Path) -> None:
    rec = recorded(tmp_path)
    for i in range(3):
        rec.record(f"q{i}", transcript(f"q{i}"), fake_result())
    import sqlite3

    assert (
        sqlite3.connect(rec.db_path)
        .execute("SELECT COUNT(*) FROM prompts")
        .fetchone()[0]
        == 1
    )
    assert rec.rate(1, "good") and not rec.rate(99, "good")
    with pytest.raises(ValueError):
        rec.rate(1, "meh")
    assert {t.id: t.rating for t in rec.all()}[1] == "good"
    assert rec.clear() == 3 and rec.count() == 0


def test_the_store_is_capped(tmp_path: Path, monkeypatch) -> None:
    import dumbledore.traces.recorder as module

    monkeypatch.setattr(module, "MAX_TRACES", 3)
    rec = recorded(tmp_path)
    for i in range(6):
        rec.record(f"q{i}", transcript(f"q{i}"), fake_result())
    assert [t.turns[0]["content"] for t in rec.list(limit=10)] == ["q5", "q4", "q3"]


def test_a_real_run_is_recorded_whole(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hi")
    registry = register_builtin_tools(ToolRegistry(), allowed_roots=[tmp_path])
    rec = recorded(tmp_path)
    replies = [
        json.dumps({"tool": "list_dir", "args": {"path": str(tmp_path)}}),
        ANSWER,
    ]

    class Model:
        async def chat(self, messages, **kw) -> str:
            return replies.pop(0)

    result = asyncio.run(
        run_agent("what files?", llm=Model(), registry=registry, trace=rec)
    )
    stored = rec.list()[0]
    assert result.ok and stored.outcome == "ok" and stored.steps == 2
    assert [t["role"] for t in stored.turns] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert json.loads(stored.turns[-1]["content"]) == {"answer": "It is noon."}
    assert (
        validate_example(
            merge_adjacent(
                [{"role": "system", "content": stored.prompt}, *stored.turns]
            )
        )
        is None
    )


def test_a_broken_recorder_never_breaks_a_run(tmp_path: Path) -> None:
    def broken(question, transcript, result):
        raise RuntimeError("disk full")

    registry = register_builtin_tools(ToolRegistry(), allowed_roots=[tmp_path])

    class Model:
        async def chat(self, messages, **kw) -> str:
            return ANSWER

    assert asyncio.run(run_agent("q", llm=Model(), registry=registry, trace=broken)).ok


# ---- turning runs into training data -------------------------------------------------------


def test_validation_rules() -> None:
    assert validate_example(GOOD) is None
    assert validate_example(GOOD[:2]) == "too short"
    assert "start with a system" in validate_example([GOOD[1], GOOD[0], GOOD[2]])  # type: ignore[operator]
    no_answer = GOOD[:3] + [{"role": "user", "content": "x"}]
    assert "does not end" in validate_example(no_answer)  # type: ignore[operator]
    bad_json = [*GOOD[:2], {"role": "assistant", "content": "I think it is noon"}]
    assert "not a valid agent step" in validate_example(bad_json)  # type: ignore[operator]
    ends_in_tool = [*GOOD[:2], {"role": "assistant", "content": CALL}]
    assert "does not end with an answer" in validate_example(ends_in_tool)  # type: ignore[operator]
    wrong_turn = [
        *GOOD[:3],
        {"role": "assistant", "content": ANSWER},
        {"role": "assistant", "content": ANSWER},
    ]
    assert "should be from the user" in validate_example(wrong_turn)  # type: ignore[operator]
    huge = [GOOD[0], {"role": "user", "content": "x" * 90_000}, GOOD[4]]
    assert validate_example(huge) == "too long"


def test_adjacent_user_messages_are_joined() -> None:
    merged = merge_adjacent(messages(("user", "a"), ("user", "b"), ("assistant", "c")))
    assert merged == [
        {"role": "user", "content": "a\n\nb"},
        {"role": "assistant", "content": "c"},
    ]


def test_which_runs_are_good_enough() -> None:
    assert is_auto_good(trace())
    for bad in (
        {"outcome": "partial"},
        {"outcome": "error"},
        {"denied": 1},
        {"tool_errors": 1},
        {"steps": 9},
    ):
        assert not is_auto_good(trace(**bad))
    traces = [
        trace(id=1),
        trace(id=2, rating="bad"),
        trace(id=3, denied=1, rating="good"),
        trace(id=4, denied=1),
    ]
    assert [t.id for t in select_traces(traces)] == [1, 3]
    assert [t.id for t in select_traces(traces, only_rated=True)] == [3]


def test_build_examples_reports_what_it_left_out() -> None:
    broken = trace(
        id=5,
        turns=[
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "not json"},
        ],
    )
    examples, skipped = build_examples([trace(id=1), trace(id=2, rating="bad"), broken])
    assert len(examples) == 1 and sum(skipped.values()) == 2
    assert "rated bad or not good enough" in skipped


def test_dedupe_and_stable_split() -> None:
    one = {"messages": GOOD}
    other = {"messages": [GOOD[0], {"role": "user", "content": "different"}, *GOOD[2:]]}
    assert len(dedupe([one, one, other])) == 2
    many = [
        {"messages": [GOOD[0], {"role": "user", "content": f"q{i}"}, *GOOD[2:]]}
        for i in range(60)
    ]
    train, valid = split(many, 0.1)
    assert len(train) + len(valid) == 60 and 1 <= len(valid) <= 15
    assert split(many, 0.1) == (
        train,
        valid,
    )  # the same data always splits the same way
    _tiny_train, tiny_valid = split(many[:2], 0.0)
    assert len(tiny_valid) == 1


def test_files_are_private_and_not_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "out" / "data.jsonl"
    assert write_jsonl([{"messages": GOOD}], path) == 1
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    with pytest.raises(FileExistsError):
        write_jsonl([{"messages": GOOD}], path)
    write_jsonl([{"messages": GOOD}, {"messages": GOOD}], path, force=True)
    assert len(read_jsonl(path)) == 2


def test_reading_rejects_bad_files(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text("not json\n")
    with pytest.raises(ValueError, match="line 1 is not JSON"):
        read_jsonl(path)
    path.write_text(json.dumps({"messages": GOOD[:2]}) + "\n")
    with pytest.raises(ValueError, match="too short"):
        read_jsonl(path)
    path.write_text("[1]\n")
    with pytest.raises(ValueError, match="not an object"):
        read_jsonl(path)


def test_stats() -> None:
    no_tool = {"messages": [GOOD[0], GOOD[1], {"role": "assistant", "content": ANSWER}]}
    info = stats([{"messages": GOOD}, no_tool])
    assert (
        info["examples"] == 2
        and info["answered_without_tools"] == 1
        and info["tool_calls"] == {"list_dir": 1}
    )


def test_the_built_in_examples_are_valid_and_impersonal() -> None:
    examples = gold_examples()
    assert len(examples) >= 10
    blob = json.dumps(examples)
    assert str(Path.home()) not in blob and getpass.getuser() not in blob
    assert "CWD: ~/project" in blob
    info = stats(examples)
    assert {"read_file", "apply_patch", "run_tests", "repo_map"} <= set(
        info["tool_calls"]
    )
    for example in examples:
        assert validate_example(example["messages"]) is None


# ---- command line ------------------------------------------------------------------------------


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "proj"
    root.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setenv("DUMBLEDORE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DUMBLEDORE_ALLOWED_ROOTS", str(root))
    monkeypatch.setenv("DUMBLEDORE_CONFIG_FILE", str(tmp_path / "none.toml"))
    monkeypatch.delenv("DUMBLEDORE_TRACES", raising=False)
    return tmp_path


def fake_model(monkeypatch, replies: list[dict]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        content = json.dumps(replies.pop(0))
        return httpx.Response(
            200, json={"choices": [{"message": {"content": content}}]}
        )

    monkeypatch.setattr(
        cli,
        "_make_client",
        lambda s: LLMClient(
            s.base_url, s.model, transport=httpx.MockTransport(handler)
        ),
    )


def test_recording_is_off_by_default_and_opt_in(env: Path, monkeypatch) -> None:
    fake_model(monkeypatch, [{"answer": "hi"}])
    runner.invoke(app, ["ask", "hello"])
    assert "Recording: off" in runner.invoke(app, ["traces", "status"]).stdout
    assert "Stored runs: 0" in runner.invoke(app, ["traces", "status"]).stdout
    monkeypatch.setenv("DUMBLEDORE_TRACES", "true")
    fake_model(monkeypatch, [{"answer": "hi again"}])
    assert runner.invoke(app, ["ask", "hello again"]).exit_code == 0
    status = runner.invoke(app, ["traces", "status"]).stdout
    assert "Recording: ON" in status and "Stored runs: 1" in status


def seed(env: Path, count: int = 4) -> TraceRecorder:
    rec = TraceRecorder(env / "data")
    for i in range(count):
        rec.record(f"question {i}", transcript(f"question {i}"), fake_result())
    return rec


def test_list_show_rate_clear(env: Path) -> None:
    seed(env, 2)
    assert "question 1" in runner.invoke(app, ["traces", "list"]).stdout
    assert "[user] question 0" in runner.invoke(app, ["traces", "show", "1"]).stdout
    assert runner.invoke(app, ["traces", "show", "99"]).exit_code == 1
    assert runner.invoke(app, ["traces", "rate", "1", "good"]).exit_code == 0
    assert runner.invoke(app, ["traces", "rate", "1", "meh"]).exit_code == 1
    assert runner.invoke(app, ["traces", "rate", "99", "good"]).exit_code == 1
    assert "rating=good" in runner.invoke(app, ["traces", "list"]).stdout
    assert runner.invoke(app, ["traces", "clear"], input="n\n").exit_code == 1
    assert "Deleted 2" in runner.invoke(app, ["traces", "clear", "--yes"]).stdout
    assert "Nothing recorded" in runner.invoke(app, ["traces", "list"]).stdout


def test_export_writes_train_and_validation_files(env: Path) -> None:
    seed(env, 30)
    out = env / "out" / "mine.jsonl"
    res = runner.invoke(app, ["traces", "export", str(out)])
    assert res.exit_code == 0, res.stdout
    train, valid = out.with_name("mine.train.jsonl"), out.with_name("mine.valid.jsonl")
    assert len(read_jsonl(train)) + len(read_jsonl(valid)) == 30 and read_jsonl(valid)
    assert "your own conversations" in res.stdout
    again = runner.invoke(app, ["traces", "export", str(out)])
    assert again.exit_code == 1 and "--force" in again.stdout
    assert runner.invoke(app, ["traces", "export", str(out), "--force"]).exit_code == 0


def test_export_only_rated_gold_and_empty(env: Path) -> None:
    out = env / "e.jsonl"
    assert (
        runner.invoke(app, ["traces", "export", str(out)]).exit_code == 1
    )  # nothing yet
    seed(env, 3)
    assert (
        runner.invoke(app, ["traces", "export", str(out), "--only-rated"]).exit_code
        == 1
    )
    runner.invoke(app, ["traces", "rate", "1", "good"])
    assert (
        runner.invoke(
            app, ["traces", "export", str(out), "--only-rated", "--validation", "0"]
        ).exit_code
        == 0
    )
    assert len(read_jsonl(out.with_name("e.train.jsonl"))) >= 1
    gold_only = env / "g.jsonl"
    res = runner.invoke(
        app, ["traces", "export", str(gold_only), "--gold", "--only-rated"]
    )
    assert res.exit_code == 0 and "apply_patch" in res.stdout


def test_eval_can_try_another_model(env: Path, monkeypatch) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content)["model"])
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps({"answer": "4"})}}]},
        )

    monkeypatch.setattr(
        cli,
        "_make_client",
        lambda s: LLMClient(
            s.base_url, s.model, transport=httpx.MockTransport(handler)
        ),
    )
    runner.invoke(
        app,
        [
            "eval",
            "run",
            "--live",
            "--case",
            "answer-without-tools",
            "--model",
            "dumbledore-tuned",
        ],
    )
    assert seen and set(seen) == {"dumbledore-tuned"}


# ---- the training script -----------------------------------------------------------------------------


def load_script():
    path = Path(__file__).parent.parent / "training" / "finetune.py"
    spec = importlib.util.spec_from_file_location("finetune", path)
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def test_the_training_script_checks_data_without_a_gpu(tmp_path: Path, capsys) -> None:
    script = load_script()
    train = tmp_path / "t.jsonl"
    write_jsonl(gold_examples(), train)
    assert script.main(["--train", str(train), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert '"examples": 13' in out and "Dry run: nothing was trained." in out
    assert "Only 13 training examples" in out and "No validation file" in out


def test_the_training_script_rejects_unusable_data(tmp_path: Path, capsys) -> None:
    script = load_script()
    bad = tmp_path / "bad.jsonl"
    bad.write_text("nope\n")
    assert script.main(["--train", str(bad), "--dry-run"]) == 1
    assert "not usable" in capsys.readouterr().err
    assert script.main(["--train", str(tmp_path / "missing.jsonl"), "--dry-run"]) == 1


def test_advice_is_honest_about_small_data() -> None:
    script = load_script()
    notes = script.advice(
        {
            "examples": 5,
            "answered_without_tools": 4,
            "tool_calls": {"read_file": 1},
            "validation_examples": 0,
        }
    )
    assert len(notes) == 4
    assert (
        script.advice(
            {
                "examples": 500,
                "answered_without_tools": 10,
                "tool_calls": {f"t{i}": 1 for i in range(6)},
                "validation_examples": 50,
            }
        )
        == []
    )


def test_a_hand_off_ends_a_run_only_when_it_was_offered() -> None:
    offered = [
        {"role": "system", "content": '4. {"escalate": "<why>"}'},
        {"role": "user", "content": "rewrite everything"},
        {"role": "assistant", "content": '{"escalate": "large rewrite"}'},
    ]
    assert validate_example(offered) is None
    offered[0] = {"role": "system", "content": "no hand-off here"}
    assert "does not offer" in validate_example(offered)  # type: ignore[operator]


def _template(messages: list[dict[str, str]], generation: bool) -> str:
    text = "".join(f"<{m['role']}>{m['content']}</>" for m in messages)
    return text + ("<assistant>" if generation else "")


def test_only_the_replies_are_learned() -> None:
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "tool says"},
        {"role": "assistant", "content": "A2"},
    ]
    ids, labels = encode_for_training(
        messages, _template, lambda text: [ord(c) for c in text]
    )
    assert "".join(map(chr, ids)) == _template(messages, False)
    learned = "".join(chr(i) for i in labels if i != -100)
    assert learned == "A1</>A2</>"


def test_a_template_that_rewrites_history_is_refused() -> None:
    def odd(messages: list[dict[str, str]], generation: bool) -> str:
        return f"{len(messages)}" + _template(messages, generation)

    with pytest.raises(ValueError, match="rewrites"):
        encode_for_training(GOOD, odd, lambda text: [ord(c) for c in text])
