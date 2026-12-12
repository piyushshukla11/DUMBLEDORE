from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any, Self

import pytest
from audio_fixtures import noise, tone
from rich.console import Console
from test_voice_session import WAKE, make, stream

from dumbledore.config import Settings
from dumbledore.voice.session import heard_yes


@pytest.mark.parametrize(
    "said",
    ["yes", "Yes.", "yeah do it", "go ahead", "okay", "sure, go for it", "Confirm."],
)
def test_a_clear_yes(said: str) -> None:
    assert heard_yes(said)


@pytest.mark.parametrize(
    "said",
    [
        "no",
        "yes no",
        "don't",
        "wait",
        "yes but not that one",
        "maybe",
        "",
        "the weather is nice today and the sun is out",
        "not yet",
    ],
)
def test_anything_else_is_no(said: str) -> None:
    assert not heard_yes(said)


class Answers:
    """Turns each recording into the next line, as speech to text would."""

    def __init__(self, *texts: str) -> None:
        self.texts = list(texts)

    def transcribe(self, pcm: bytes) -> str:
        return self.texts.pop(0) if self.texts else ""


class Voice:
    def __init__(self) -> None:
        self.said: list[str] = []

    def speak(self, text: str) -> bool:
        self.said.append(text)
        return True


def spoken_answer() -> list[bytes]:
    return [noise(300), tone(800), noise(1500)]


def asking_session(answer: str, *, verifier=lambda audio: True, speaker=None, extra=()):
    """A request, then the spoken answer to the question the request asks."""
    asked: dict[str, Any] = {}
    frames = stream(WAKE, noise(500), tone(1000), noise(1500), *spoken_answer(), *extra)
    holder: list[Any] = []

    def handler(text: str) -> str:
        asked["yes"] = holder[0].confirm(
            "Should I delete the temp folder? Say yes or no."
        )
        return "Done." if asked["yes"] else "Left it alone."

    session, statuses = make(
        frames,
        transcriber=Answers("delete the temp folder", answer),
        handler=handler,
        speaker=speaker or Voice(),
        verifier=verifier,
    )
    holder.append(session)
    return session, asked, statuses


def test_the_owner_says_yes() -> None:
    session, asked, _ = asking_session("yes")
    turn = session.run_once()
    assert asked["yes"] is True and turn.reply == "Done."
    assert session._speaker.said[0] == "Should I delete the temp folder? Say yes or no."


def test_the_owner_says_no() -> None:
    session, asked, _ = asking_session("no thanks")
    session.run_once()
    assert asked["yes"] is False and "Okay, I won't." in session._speaker.said


def test_another_voice_saying_yes_is_refused() -> None:
    checks = iter([True, False])  # the request is the owner's, the yes is not
    session, asked, statuses = asking_session(
        "yes", verifier=lambda audio: next(checks)
    )
    session.run_once()
    assert asked["yes"] is False and "Access denied." in session._speaker.said
    assert "denied" in statuses


def test_silence_is_no() -> None:
    asked: dict[str, Any] = {}
    holder: list[Any] = []

    def handler(text: str) -> str:
        asked["yes"] = holder[0].confirm("Should I?")
        return "ok"

    frames = stream(WAKE, noise(500), tone(1000), noise(1500), noise(9000))
    session, _ = make(
        frames,
        transcriber=Answers("do the thing"),
        handler=handler,
        speaker=Voice(),
        verifier=lambda audio: True,
    )
    holder.append(session)
    session.run_once()
    assert asked["yes"] is False and "No answer, so I won't." in session._speaker.said


def test_without_the_voice_lock_nothing_is_asked_aloud() -> None:
    session, _ = make(stream(noise(100)), speaker=Voice())
    assert not session.can_confirm
    assert session.confirm("Should I?") is False
    assert session._speaker.said == []


class StreamVoice(Voice):
    def start(self, text: str):
        self.said.append(text)

        class Done:
            def done(self) -> bool:
                return True

            def stop(self) -> None:
                pass

            def wait(self) -> bool:
                return True

        return Done()


def test_a_question_asked_while_answering_is_put_by_the_main_loop() -> None:
    """The request runs in its own thread while the main loop reads the microphone."""
    holder: list[Any] = []
    seen: dict[str, Any] = {}

    def handler(text: str, on_text) -> str:
        seen["thread"] = threading.current_thread() is not threading.main_thread()
        seen["yes"] = holder[0].confirm("Should I open Spotify? Say yes or no.")
        return "Opened Spotify." if seen["yes"] else "Okay."

    speaker = StreamVoice()

    def frames():
        yield from stream(WAKE, noise(500), tone(1000), noise(1500))
        # A real microphone only hears the answer after the question was asked.
        while not any(line.startswith("Should I") for line in speaker.said):
            yield from stream(noise(20))
        yield from stream(*spoken_answer(), noise(3000))

    session, _ = make(
        frames(),
        transcriber=Answers("open spotify", "yes"),
        handler=lambda t: "unused",
        stream_handler=handler,
        speaker=speaker,
        verifier=lambda audio: True,
    )
    holder.append(session)
    turn = session.run_once()
    assert seen == {"thread": True, "yes": True}
    assert turn.reply == "Opened Spotify."
    assert "Should I open Spotify? Say yes or no." in session._speaker.said


def test_a_closed_request_answers_no_without_waiting() -> None:
    session, _ = make(stream(noise(100)), speaker=Voice(), verifier=lambda a: True)
    done, box = threading.Event(), {"yes": True}
    session._asks.put(("Should I?", done, box))
    session._close_asks()
    assert done.is_set() and box["yes"] is False
    assert (
        session.confirm("Should I?") is False
    )  # nothing more is asked for this request


class WantsTool:
    def __init__(self, step: dict[str, Any]) -> None:
        self.step = step
        self.turn = 0
        self.prompts: list[str] = []

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def chat(self, messages, **_kw) -> str:
        self.prompts.append(messages[0].content)
        self.turn += 1
        return json.dumps(self.step if self.turn == 1 else {"answer": "done"})


def _ask(tmp_path: Path, step: dict[str, Any], answers: list[bool], **kw):
    from dumbledore import cli

    questions: list[str] = []

    def confirm(question: str) -> bool:
        questions.append(question)
        return answers.pop(0)

    settings = Settings(
        data_dir=tmp_path / "data", allowed_roots=[tmp_path], memory_enabled=False
    )
    model = WantsTool(step)
    result = asyncio.run(
        cli._ask_with_client(
            settings,
            "do it",
            Console(quiet=True),
            model,
            voice=True,
            confirm_aloud=confirm,
            **kw,
        )
    )
    return result, questions, model


def test_a_change_needs_one_spoken_yes(tmp_path: Path) -> None:
    target = tmp_path / "note.txt"
    step = {"tool": "write_file", "args": {"path": str(target), "content": "hi"}}
    _, questions, _ = _ask(tmp_path, step, [True])
    assert target.read_text() == "hi"
    assert questions == [f"Should I write file with path {target}? Say yes or no."]


def test_a_no_leaves_it_alone(tmp_path: Path) -> None:
    target = tmp_path / "note.txt"
    step = {"tool": "write_file", "args": {"path": str(target), "content": "hi"}}
    _ask(tmp_path, step, [False])
    assert not target.exists()


def test_a_command_is_read_out_and_needs_a_second_yes(tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    step = {"tool": "run_command", "args": {"command": f"touch {marker}"}}
    _, questions, _ = _ask(tmp_path, step, [True, False], allow_actions=True)
    assert not marker.exists()
    assert len(questions) == 2 and f"run the command touch {marker}" in questions[1]
    assert "Say yes again" in questions[1]


def test_two_yeses_run_the_command(tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    step = {"tool": "run_command", "args": {"command": f"touch {marker}"}}
    _ask(tmp_path, step, [True, True], allow_actions=True)
    assert marker.exists()


def test_a_blocked_command_is_never_even_asked(tmp_path: Path) -> None:
    step = {"tool": "run_command", "args": {"command": "rm -rf /"}}
    _, questions, _ = _ask(tmp_path, step, [True, True], allow_actions=True)
    assert questions == []


def test_voice_requests_have_no_plan_step(tmp_path: Path) -> None:
    _, _, model = _ask(tmp_path, {"answer": "hi"}, [])
    assert '"plan"' not in model.prompts[0]


def test_the_primed_voice_prompt_matches_the_real_one(tmp_path: Path) -> None:
    """The server only reuses its work when the instructions are identical."""
    from dumbledore import cli

    settings = Settings(
        data_dir=tmp_path / "data", allowed_roots=[tmp_path], memory_enabled=False
    )
    _, _, model = _ask(tmp_path, {"answer": "hi"}, [])
    primed = cli._voice_prime_messages(settings, False, model)[0]["content"]
    assert primed == model.prompts[0]


@pytest.mark.parametrize(
    ("reply", "claims"),
    [
        ("Opening Firefox and telling you a fun fact, I'll do that now.", True),
        ("Sure, opening YouTube.", True),
        ("I've opened the browser.", True),
        ("I'll list the files in your Downloads folder.", True),
        ("I will check that for you.", True),
        ("The sky looks blue because air scatters blue light most.", False),
        ("Opening hours are nine to five.", False),
        ("Started in 1990, the company grew fast.", False),
    ],
)
def test_claims_of_actions(reply: str, claims: bool) -> None:
    from dumbledore.cli import claims_an_action

    assert claims_an_action(reply) is claims


class Null:
    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None


def _voice(tmp_path: Path, monkeypatch, answer):
    from dumbledore import cli

    asked: list[str] = []

    async def fake_ask(settings, question, console, client, **kw):
        asked.append(question)
        return answer

    monkeypatch.setattr(cli, "_ask_with_client", fake_ask)
    monkeypatch.setattr(cli, "_make_client", lambda settings: Null())
    handler = cli._voice_handler(
        Settings(data_dir=tmp_path, fast_paths=False, voice_router=False),
        Console(quiet=True),
        False,
    )
    return handler, asked


def test_a_described_action_is_asked_for_once_more(tmp_path: Path, monkeypatch) -> None:
    from test_voice_memory import wrote

    from dumbledore.agent.loop import AgentResult

    done = AgentResult(ok=True, answer="Saved it.", events=[wrote("/d/a.txt")])
    handler, asked = _voice_many(
        tmp_path,
        monkeypatch,
        [AgentResult(ok=True, answer="I will create the file now."), done],
    )
    assert handler("make a file called a") == "Saved it."
    assert len(asked) == 2 and "Do it now with a tool call" in asked[1]


def test_a_second_description_is_still_not_read_out(
    tmp_path: Path, monkeypatch
) -> None:
    from dumbledore.agent.loop import AgentResult

    handler, asked = _voice_many(
        tmp_path,
        monkeypatch,
        [AgentResult(ok=True, answer="Opening Spotify now.")] * 2,
    )
    assert handler("open spotify") == (
        "I didn't manage to do that. Could you say it again, more simply?"
    )
    assert len(asked) == 2  # asked once more, never in a loop


def _voice_many(tmp_path: Path, monkeypatch, answers):
    from dumbledore import cli

    answers = list(answers)
    asked: list[str] = []

    async def fake_ask(settings, question, console, client, **kw):
        asked.append(question)
        return answers.pop(0)

    monkeypatch.setattr(cli, "_ask_with_client", fake_ask)
    monkeypatch.setattr(cli, "_make_client", lambda settings: Null())
    handler = cli._voice_handler(
        Settings(data_dir=tmp_path, fast_paths=False, voice_router=False),
        Console(quiet=True),
        False,
    )
    return handler, asked


def test_spoken_questions_leave_out_contents_and_edits() -> None:
    from dumbledore.cli import spoken_action

    edits = {"path": "/n.txt", "edits": [{"old": "a", "new": "b"}]}
    assert spoken_action("apply_patch", edits) == "apply patch with path /n.txt"
    written = {"path": "/n.txt", "content": "x", "overwrite": False}
    assert spoken_action("write_file", written) == "write file with path /n.txt"


def test_only_the_name_gets_a_yes(tmp_path: Path, monkeypatch) -> None:
    from dumbledore.agent.loop import AgentResult

    handler, asked = _voice(tmp_path, monkeypatch, AgentResult(ok=True, answer="x"))
    assert handler("Dumbledore.") == "Yes?"
    assert asked == []


def test_voice_replies_are_capped(tmp_path: Path) -> None:
    from dumbledore import cli

    settings = Settings(data_dir=tmp_path)
    assert cli._make_voice_client(settings).max_tokens == 400
    assert cli._make_client(settings).max_tokens == settings.max_reply_tokens


def test_raw_tool_output_is_never_read_aloud(tmp_path: Path, monkeypatch) -> None:
    from dumbledore.agent.loop import AgentResult

    raw = "<tool_output tool='summarize' ok='false'>error: Not a regular file</tool_output>"
    handler, _ = _voice(tmp_path, monkeypatch, AgentResult(ok=True, answer=raw))
    assert handler("summarise the readme") == "Sorry, that didn't work."
