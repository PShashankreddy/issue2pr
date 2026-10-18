"""File-system tools. Every path is confined to the workspace root."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

MAX_READ_CHARS = 20_000
MAX_SEARCH_RESULTS = 50
MAX_LIST_ENTRIES = 300
MAX_SEARCH_FILE_BYTES = 1_000_000
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache", ".mypy_cache"}


class ToolError(Exception):
    """A problem the model should be told about (bad path, no match, ...)."""


class Workspace:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise ValueError(f"Workspace is not a directory: {self.root}")

    def resolve(self, rel: str) -> Path:
        p = (self.root / rel).resolve()
        if p != self.root and self.root not in p.parents:
            raise ToolError(f"Path escapes the workspace: {rel}")
        return p

    def _rel(self, p: Path) -> str:
        return p.relative_to(self.root).as_posix()

    def _iter_files(self, base: Path):
        for p in sorted(base.rglob("*")):
            if any(part in SKIP_DIRS for part in p.relative_to(self.root).parts):
                continue
            if p.is_file():
                yield p

    def snapshot(self) -> dict[str, str]:
        """Map of relative path -> content hash, for detecting what changed."""
        snap: dict[str, str] = {}
        for p in self._iter_files(self.root):
            try:
                snap[self._rel(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
            except OSError:
                pass
        return snap

    # ---- tools -------------------------------------------------------------
    def list_files(self, path: str = ".") -> str:
        base = self.resolve(path)
        if not base.is_dir():
            raise ToolError(f"Not a directory: {path}")
        files = [self._rel(p) for p in self._iter_files(base)]
        if not files:
            return "(no files)"
        extra = len(files) - MAX_LIST_ENTRIES
        out = "\n".join(files[:MAX_LIST_ENTRIES])
        return out + (f"\n... and {extra} more files" if extra > 0 else "")

    def read_file(self, path: str, start_line: int = 1, end_line: int = 0) -> str:
        p = self.resolve(path)
        if not p.is_file():
            raise ToolError(f"File not found: {path}")
        text = p.read_bytes().decode("utf-8", errors="replace")
        lines = text.replace("\r\n", "\n").split("\n")
        total = len(lines)
        start = max(start_line, 1)
        end = total if end_line <= 0 else min(end_line, total)
        if start > total:
            raise ToolError(f"start_line {start} is past end of file ({total} lines)")
        out, size = [], 0
        for i in range(start, end + 1):
            row = f"{i:>5} | {lines[i - 1]}"
            size += len(row) + 1
            if size > MAX_READ_CHARS:
                out.append(f"... truncated at line {i - 1}; call again with start_line={i}")
                break
            out.append(row)
        return f"[{path}: lines {start}-{end} of {total}]\n" + "\n".join(out)

    def search_code(self, pattern: str, path: str = ".") -> str:
        try:
            rx = re.compile(pattern)
        except re.error as e:
            raise ToolError(f"Invalid regex: {e}")
        base = self.resolve(path)
        if not base.exists():
            raise ToolError(f"Path not found: {path}")
        files = [base] if base.is_file() else self._iter_files(base)
        hits: list[str] = []
        for f in files:
            try:
                if f.stat().st_size > MAX_SEARCH_FILE_BYTES:
                    continue
                text = f.read_bytes().decode("utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for n, line in enumerate(text.splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{self._rel(f)}:{n}: {line.strip()[:200]}")
                    if len(hits) >= MAX_SEARCH_RESULTS:
                        return "\n".join(hits) + f"\n... stopped at {MAX_SEARCH_RESULTS} results; narrow the pattern or path"
        return "\n".join(hits) if hits else "No matches."

    def edit_file(self, path: str, old_str: str, new_str: str) -> str:
        p = self.resolve(path)
        if not p.is_file():
            raise ToolError(f"File not found: {path} (use create_file for new files)")
        if not old_str:
            raise ToolError("old_str must not be empty")
        raw = p.read_bytes().decode("utf-8")
        crlf = "\r\n" in raw
        text = raw.replace("\r\n", "\n")
        old = old_str.replace("\r\n", "\n")
        new = new_str.replace("\r\n", "\n")
        count = text.count(old)
        if count == 0:
            raise ToolError(
                "old_str not found. It must match the file exactly, including "
                "whitespace and indentation. Use read_file to copy the exact text."
            )
        if count > 1:
            raise ToolError(
                f"old_str matches {count} places. Include more surrounding lines so it is unique."
            )
        text = text.replace(old, new, 1)
        if crlf:
            text = text.replace("\n", "\r\n")
        p.write_bytes(text.encode("utf-8"))
        return f"Edited {path}: replaced 1 occurrence."

    def create_file(self, path: str, content: str) -> str:
        p = self.resolve(path)
        if p.exists():
            raise ToolError(f"{path} already exists; use edit_file to change it")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content.encode("utf-8"))
        return f"Created {path} ({len(content.splitlines())} lines)."


def diff_snapshots(before: dict[str, str], after: dict[str, str]) -> dict[str, list[str]]:
    return {
        "added": sorted(set(after) - set(before)),
        "modified": sorted(p for p in before if p in after and before[p] != after[p]),
        "deleted": sorted(set(before) - set(after)),
    }
