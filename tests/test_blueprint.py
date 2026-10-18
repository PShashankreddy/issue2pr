from helpers import LocalRunner

from swe_agent.blueprint.blueprint import Blueprint, BlueprintConfig, classify
from swe_agent.llm.base import LLMResponse, ToolCall
from swe_agent.llm.fake import ScriptedClient
from swe_agent.sandbox.base import CommandResult
from swe_agent.tools.fs_tools import Workspace, diff_snapshots

BUGGY = "def add(a, b):\n    return a - b  # BUG\n"
TEST = "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"


def call(name, **args):
    return LLMResponse(tool_calls=[ToolCall(name=name, args=args, id=name)], input_tokens=10, output_tokens=5)


def edit(old, new, path="calc.py"):
    return call("edit_file", path=path, old_str=old, new_str=new)


def finish(msg="done"):
    return call("finish", summary=msg)


def make(tmp_path, responses, tests=True, **cfg):
    (tmp_path / "calc.py").write_text(BUGGY)
    if tests:
        (tmp_path / "test_calc.py").write_text(TEST)
    client = ScriptedClient(responses)
    bp = Blueprint(client, Workspace(tmp_path), LocalRunner(tmp_path), BlueprintConfig(**cfg))
    return bp, client


def test_passes_first_try(tmp_path):
    bp, _ = make(tmp_path, [edit("a - b  # BUG", "a + b"), finish("fixed")])
    r = bp.run("fix add")
    assert r.status == "passed" and r.agent_steps == 1 and r.summary == "fixed"
    assert r.changed_files["modified"] == ["calc.py"] and r.warnings == []
    assert [s.name for s in r.steps] == ["baseline", "implement", "verify 1"]
    assert r.steps[0].outcome == "failed"  # baseline: the bug fails the test


def test_repair_loop_recovers_and_sees_failure_output(tmp_path):
    bp, client = make(tmp_path, [
        edit("a - b  # BUG", "a * b"), finish("first try"),   # wrong
        edit("a * b", "a + b"), finish("second try"),         # fixed after seeing the failure
    ])
    r = bp.run("fix add")
    assert r.status == "passed" and r.agent_steps == 2
    repair_prompts = [c[0].content for c in client.calls if "did not pass verification" in c[0].content]
    assert repair_prompts and "assert" in repair_prompts[0] and "calc.py" in repair_prompts[0]


def test_gives_up_after_max_repairs(tmp_path):
    wrong = [edit("a - b  # BUG", "a * b"), finish()]
    again = [edit("a * b", "a * b ", ), finish()]  # still wrong
    bp, _ = make(tmp_path, wrong + again + again, max_repair_attempts=2)
    r = bp.run("fix add")
    assert r.status == "failed" and r.agent_steps == 3
    assert "Needs human review" in r.summary and "assert" in r.final_test_output


def test_token_budget_stops_the_run(tmp_path):
    bp, _ = make(tmp_path, [call("list_files") for _ in range(30)], total_max_tokens=20)
    r = bp.run("x")
    assert r.status == "budget_exhausted"


def test_weakening_a_test_is_flagged(tmp_path):
    bp, _ = make(tmp_path, [edit("== 5", "== -1", path="test_calc.py"), finish("made it pass")])
    r = bp.run("fix add")
    assert r.status == "passed"
    assert any("test_calc.py" in w for w in r.warnings)


def test_no_changes_counts_as_failure(tmp_path):
    bp, client = make(tmp_path, [finish(), finish()], max_repair_attempts=1)
    r = bp.run("x")
    assert r.status == "failed"
    assert "not changed any files" in client.calls[-1][0].content


def test_no_tests_is_not_a_pass(tmp_path):
    bp, _ = make(tmp_path, [edit("a - b  # BUG", "a + b"), finish()], tests=False, max_repair_attempts=0)
    r = bp.run("x")
    assert r.status == "failed" and r.steps[-1].outcome == "no_tests"


def test_llm_failure_reported(tmp_path):
    bp, _ = make(tmp_path, [])
    assert bp.run("x").status == "error"


def test_classify_and_diff():
    assert classify(CommandResult(0, "")) == "passed"
    assert classify(CommandResult(1, "")) == "failed"
    assert classify(CommandResult(5, "")) == "no_tests"
    assert classify(CommandResult(2, "")) == "error"
    assert classify(CommandResult(-1, "", timed_out=True)) == "timeout"
    d = diff_snapshots({"a": "1", "b": "2"}, {"b": "3", "c": "4"})
    assert d == {"added": ["c"], "modified": ["b"], "deleted": ["a"]}
