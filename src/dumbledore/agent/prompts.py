from __future__ import annotations

CODE_WORKFLOW = """\
This is a coding task. Work in small, checked steps:
1. Use repo_map to find where the relevant code lives, then read_file only the parts you need.
2. Change code with apply_patch using small exact edits. The user reviews each diff.
3. Run run_tests after a change. If tests fail, read the failure, fix the cause and run them
   again. Stop after three failed rounds and explain what you found instead of guessing.
4. Never edit a test just to make it pass unless the task says to. Do not touch files the task
   does not need.
5. Finish with a short summary: what you changed, and whether the tests pass.
"""

FIX_TESTS_FIRST = (
    "First run run_tests. If they all pass, say so and stop. If some fail, find the cause "
    "and fix it as described above."
)


def code_prompt(task: str, *, fix_tests: bool = False) -> str:
    """Wrap a coding request in the working method the agent should follow."""
    parts = [CODE_WORKFLOW]
    if fix_tests:
        parts.append(FIX_TESTS_FIRST)
    parts.append(
        f"Task: {task.strip()}"
        if task.strip()
        else "Task: make the failing tests pass."
    )
    return "\n".join(parts)
