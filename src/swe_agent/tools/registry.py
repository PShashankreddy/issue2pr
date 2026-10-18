"""Tool registry: schemas for the model, validated dispatch for the loop."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from swe_agent.llm.base import ToolSpec
from swe_agent.tools.fs_tools import ToolError, Workspace

_PY_TYPES = {"string": str, "integer": int, "boolean": bool}


@dataclass
class Tool:
    spec: ToolSpec
    fn: Callable[..., str]


def _schema(props: dict[str, dict], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required}


class ToolRegistry:
    def __init__(self, tools: list[Tool]):
        self._tools = {t.spec.name: t for t in tools}

    def specs(self) -> list[ToolSpec]:
        return [t.spec for t in self._tools.values()]

    def execute(self, name: str, args: dict[str, Any]) -> str:
        """Run a tool. Never raises: problems come back as 'ERROR: ...' text
        so the model can read them and correct itself."""
        tool = self._tools.get(name)
        if tool is None:
            return f"ERROR: unknown tool '{name}'. Available: {', '.join(self._tools)}"
        try:
            clean = self._validate(tool.spec, args or {})
            return tool.fn(**clean)
        except ToolError as e:
            return f"ERROR: {e}"
        except Exception as e:  # defensive: a tool bug must not crash the run
            return f"ERROR: tool '{name}' failed: {type(e).__name__}: {e}"

    @staticmethod
    def _validate(spec: ToolSpec, args: dict[str, Any]) -> dict[str, Any]:
        props = spec.parameters.get("properties", {})
        for req in spec.parameters.get("required", []):
            if req not in args:
                raise ToolError(f"missing required argument '{req}'")
        clean: dict[str, Any] = {}
        for key, value in args.items():
            if key not in props:
                raise ToolError(f"unknown argument '{key}'. Allowed: {', '.join(props)}")
            want = _PY_TYPES.get(props[key].get("type", "string"), str)
            if want is int and isinstance(value, (float, str)) and not isinstance(value, bool):
                try:  # weaker models often send numbers as floats or strings
                    value = int(value)
                except ValueError:
                    raise ToolError(f"argument '{key}' must be an integer")
            if not isinstance(value, want) or (want is int and isinstance(value, bool)):
                raise ToolError(f"argument '{key}' must be of type {props[key].get('type')}")
            clean[key] = value
        return clean


def build_fs_tools(ws: Workspace) -> list[Tool]:
    S = lambda d: {"type": "string", "description": d}
    I = lambda d: {"type": "integer", "description": d}
    return [
            Tool(
                ToolSpec("list_files", "List files in the workspace (recursively).",
                         _schema({"path": S("Directory relative to workspace root. Default '.'")}, [])),
                ws.list_files,
            ),
            Tool(
                ToolSpec("read_file", "Read a file with line numbers. Use start_line/end_line for large files.",
                         _schema({"path": S("File path"),
                                  "start_line": I("First line (1-based). Default 1"),
                                  "end_line": I("Last line, 0 means end of file")}, ["path"])),
                ws.read_file,
            ),
            Tool(
                ToolSpec("search_code", "Regex search across files. Returns path:line: text.",
                         _schema({"pattern": S("Python regular expression"),
                                  "path": S("File or directory to search. Default '.'")}, ["pattern"])),
                ws.search_code,
            ),
            Tool(
                ToolSpec("edit_file", "Replace exactly one occurrence of old_str with new_str in an existing file.",
                         _schema({"path": S("File path"),
                                  "old_str": S("Exact existing text (must be unique in the file)"),
                                  "new_str": S("Replacement text")}, ["path", "old_str", "new_str"])),
                ws.edit_file,
            ),
            Tool(
                ToolSpec("create_file", "Create a new file. Fails if it already exists.",
                         _schema({"path": S("File path"), "content": S("Full file contents")},
                                 ["path", "content"])),
                ws.create_file,
            ),
    ]


def build_fs_registry(ws: Workspace) -> ToolRegistry:
    return ToolRegistry(build_fs_tools(ws))
