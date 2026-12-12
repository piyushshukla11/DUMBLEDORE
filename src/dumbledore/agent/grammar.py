"""A JSON schema that lets a model write only valid steps.

A local server (llama.cpp, Ollama) turns the schema into a grammar and forces every token
to follow it. The plain step schema allows any tool name and any arguments, so a small model
can still invent a tool or misspell an argument. This one lists each real tool with its own
argument shape, so that cannot happen. The result is still validated in code afterwards: the
grammar helps the model, it is not what keeps anyone safe.
"""

from __future__ import annotations

import json
from typing import Any

from dumbledore.tools.base import ToolRegistry

# Keywords that only the validator in code needs. Leaving them out keeps the grammar small.
_DROP = frozenset(
    {
        "title",
        "default",
        "description",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minItems",
        "maxItems",
        "pattern",
        "format",
    }
)
# Keywords a grammar converter may not support; a tool using one gets a loose `args`.
_UNSUPPORTED = frozenset(
    {
        "patternProperties",
        "if",
        "then",
        "else",
        "not",
        "$dynamicRef",
        "dependentSchemas",
    }
)


def _walk(node: Any, prefix: str, *, in_properties: bool = False) -> Any:
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for key, value in node.items():
            if not in_properties and key in _DROP:
                continue
            if (
                key == "$ref"
                and isinstance(value, str)
                and value.startswith("#/$defs/")
            ):
                out[key] = f"#/$defs/{prefix}{value.removeprefix('#/$defs/')}"
            elif key == "$defs" and isinstance(value, dict):
                out[key] = {
                    f"{prefix}{name}": _walk(sub, prefix) for name, sub in value.items()
                }
            else:
                out[key] = _walk(value, prefix, in_properties=(key == "properties"))
        return out
    if isinstance(node, list):
        return [_walk(item, prefix) for item in node]
    return node


def _supported(node: Any) -> bool:
    if isinstance(node, dict):
        return not (_UNSUPPORTED & node.keys()) and all(
            _supported(value) for value in node.values()
        )
    if isinstance(node, list):
        return all(_supported(item) for item in node)
    return True


def _args_schema(parameters: dict[str, Any], prefix: str) -> tuple[dict, dict]:
    """The tool's argument schema, with its own definitions moved out to share the root."""
    if not _supported(parameters):
        return {"type": "object"}, {}
    walked = _walk(parameters, prefix)
    defs = walked.pop("$defs", {})
    if "properties" in walked and "additionalProperties" not in walked:
        walked["additionalProperties"] = False
    walked.setdefault("type", "object")
    return walked, defs


def build_step_schema(
    registry: ToolRegistry,
    can_escalate: bool = False,
    allow_plan: bool = True,
    allow_answer: bool = True,
) -> dict[str, Any]:
    variants: list[dict[str, Any]] = []
    defs: dict[str, Any] = {}
    for index, tool in enumerate(registry.schemas()):
        args, tool_defs = _args_schema(tool.get("parameters", {}), f"t{index}_")
        defs.update(tool_defs)
        variants.append(
            {
                "type": "object",
                "properties": {"tool": {"const": tool["name"]}, "args": args},
                "required": ["tool", "args"],
                "additionalProperties": False,
            }
        )
    if allow_answer:
        variants.append(
            {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
                "additionalProperties": False,
            }
        )
    if allow_plan:
        variants.append(
            {
                "type": "object",
                "properties": {
                    "plan": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                    }
                },
                "required": ["plan"],
                "additionalProperties": False,
            }
        )
    if can_escalate:
        variants.append(
            {
                "type": "object",
                "properties": {"escalate": {"type": "string"}},
                "required": ["escalate"],
                "additionalProperties": False,
            }
        )
    schema: dict[str, Any] = {"anyOf": variants}
    if defs:
        schema["$defs"] = defs
    return schema


def schema_size(schema: dict[str, Any]) -> int:
    return len(json.dumps(schema, separators=(",", ":")))
