from __future__ import annotations

TEMPLATE = '''\
"""Example Dumbledore plugin: counts the words in a text file.

Plugins are ordinary Python. Read the code of any plugin before you enable it,
because it runs with your permissions. Enable this one with:

    dumbledore plugin enable {name}
"""

NAME = "{name}"
VERSION = "0.1.0"
DESCRIPTION = "Counts the words in a file inside your allowed folders"

from dumbledore.plugins.api import BaseModel, Field, PathAccessError, Risk, Tool, ToolResult


class WordCountArgs(BaseModel):
    path: str = Field(..., description="File to count words in")


class WordCount(Tool):
    name = "word_count"
    description = "Count the words in a text file"
    args_model = WordCountArgs
    risk = Risk.READ  # asks first unless you enable the plugin with --auto-read

    def __init__(self, ctx):
        self._ctx = ctx

    async def run(self, args):
        try:
            # Use the context's path check: it keeps you inside the allowed folders
            # and away from secrets such as .env files and SSH keys.
            target = self._ctx.validate_path(args.path)
            text = target.read_text(encoding="utf-8", errors="replace")
        except (PathAccessError, OSError) as exc:
            return ToolResult(ok=False, error=str(exc))
        return ToolResult(ok=True, output=f"{{len(text.split())}} words in {{target.name}}")


def tools(ctx):
    return [WordCount(ctx)]
'''


def render(name: str) -> str:
    return TEMPLATE.format(name=name)
