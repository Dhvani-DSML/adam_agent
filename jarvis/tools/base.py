"""Tool registry: how JARVIS's abilities are described to the LLM and executed.

A tool is a plain Python function plus a JSON schema. The registry:
  * exports the schemas in the OpenAI "tools" format, so the model can choose them;
  * validates the model's arguments before calling the function;
  * turns every exception into an "ERROR: ..." observation instead of crashing,
    so the agent can read the error and recover (retry, pick another tool, ...);
  * marks some tools as risky, so the agent asks the human before running them.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# A risky flag is either a constant or a function of the arguments
# (e.g. write_file is only risky when it would overwrite an existing file).
Risk = bool | Callable[[dict[str, Any]], bool]


@dataclass
class ToolContext:
    """Everything a tool may need from the outside world, passed in explicitly."""

    workspace: Path
    data_dir: Path
    memory: Any = None          # jarvis.memory.Memory
    interactive: bool = True    # False in watch mode: nobody is at the keyboard
    ask_user: Callable[[str], str] | None = None


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., Any]
    risky: Risk = False

    def schema(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}

    def is_risky(self, args: dict[str, Any]) -> bool:
        return self.risky(args) if callable(self.risky) else bool(self.risky)


def build_params(params: dict[str, Any], required: list[str] | None) -> dict[str, Any]:
    """Shorthand -> JSON schema. `("string", "desc")` or a full schema dict per parameter."""
    props = {}
    for name, spec in params.items():
        props[name] = {"type": spec[0], "description": spec[1]} if isinstance(spec, tuple) else spec
    return {"type": "object", "properties": props, "required": list(params) if required is None else required}


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, name: str, description: str, params: dict[str, Any] | None = None,
                 required: list[str] | None = None, risky: Risk = False) -> Callable:
        def decorator(func: Callable) -> Callable:
            self._tools[name] = Tool(name, description, build_params(params or {}, required), func, risky)
            return func
        return decorator

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self._tools.values()]

    def execute(self, name: str, args: dict[str, Any]) -> str:
        tool = self._tools.get(name)
        if tool is None:
            return f"ERROR: unknown tool '{name}'. Available tools: {', '.join(self._tools)}"
        schema = tool.parameters
        missing = [p for p in schema.get("required", []) if p not in args]
        if missing:
            return f"ERROR: missing required argument(s) for {name}: {', '.join(missing)}"
        unknown = [a for a in args if a not in schema.get("properties", {})]
        if unknown:
            return f"ERROR: unexpected argument(s) for {name}: {', '.join(unknown)}"
        try:
            result = tool.func(**args)
        except Exception as exc:  # the agent sees the error and can adapt
            return f"ERROR: {type(exc).__name__}: {exc}"
        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False, indent=1, default=str)
