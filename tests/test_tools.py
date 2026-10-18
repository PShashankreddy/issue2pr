import pytest

from swe_agent.tools.fs_tools import ToolError, Workspace
from swe_agent.tools.registry import build_fs_registry


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "a.py").write_text("def f():\n    return 1\n\ndef g():\n    return 1\n")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "b.py").write_text("x = 'needle'\n")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "hidden.py").write_text("needle\n")
    return Workspace(tmp_path)


def test_list_files_skips_git(ws):
    out = ws.list_files()
    assert "a.py" in out and "pkg/b.py" in out and ".git" not in out


def test_path_escape_rejected(ws):
    with pytest.raises(ToolError):
        ws.read_file("../outside.txt")
    with pytest.raises(ToolError):
        ws.read_file("/etc/passwd")


def test_read_file_numbers_lines_and_slices(ws):
    out = ws.read_file("a.py", start_line=2, end_line=2)
    assert "    2 |     return 1" in out and "def g" not in out


def test_search_finds_and_skips_git(ws):
    out = ws.search_code("needle")
    assert "pkg/b.py:1" in out and ".git" not in out
    assert ws.search_code("zzz_nothing") == "No matches."
    with pytest.raises(ToolError):
        ws.search_code("(")


def test_edit_unique_ok(ws):
    ws.edit_file("a.py", "def f():\n    return 1", "def f():\n    return 2")
    assert "return 2" in (ws.root / "a.py").read_text()


def test_edit_ambiguous_and_missing(ws):
    with pytest.raises(ToolError, match="matches 2"):
        ws.edit_file("a.py", "return 1", "return 2")
    with pytest.raises(ToolError, match="not found"):
        ws.edit_file("a.py", "nope", "x")


def test_edit_preserves_crlf(tmp_path):
    (tmp_path / "w.txt").write_bytes(b"one\r\ntwo\r\nthree\r\n")
    Workspace(tmp_path).edit_file("w.txt", "two", "TWO")
    assert (tmp_path / "w.txt").read_bytes() == b"one\r\nTWO\r\nthree\r\n"


def test_create_file(ws):
    ws.create_file("new/dir/t.py", "print(1)\n")
    assert (ws.root / "new/dir/t.py").exists()
    with pytest.raises(ToolError, match="already exists"):
        ws.create_file("a.py", "x")


def test_registry_returns_errors_as_text(ws):
    reg = build_fs_registry(ws)
    assert reg.execute("nope", {}).startswith("ERROR: unknown tool")
    assert "missing required argument" in reg.execute("read_file", {})
    assert "unknown argument" in reg.execute("read_file", {"path": "a.py", "bogus": 1})
    assert "ERROR" in reg.execute("read_file", {"path": "../x"})


def test_registry_coerces_numeric_strings(ws):
    reg = build_fs_registry(ws)
    out = reg.execute("read_file", {"path": "a.py", "start_line": "2", "end_line": 3.0})
    assert "lines 2-3" in out
