import subprocess

import pytest

from swe_agent.sandbox.docker_sandbox import CommandResult, DockerSandbox, _truncate
from swe_agent.tools.sandbox_tools import build_sandbox_tools
from swe_agent.tools.registry import ToolRegistry


# ---------- unit tests: no Docker needed ------------------------------------
def test_command_has_security_flags(tmp_path):
    cmd = DockerSandbox(tmp_path)._build_cmd("echo hi", "n1")
    joined = " ".join(cmd)
    for flag in ["--rm", "--network none", "--cap-drop ALL", "--security-opt no-new-privileges",
                 "--memory 512m", "--memory-swap 512m", "--pids-limit 256", "--cpus 1.0"]:
        assert flag in joined, flag
    assert f"source={tmp_path.resolve()},target=/workspace" in joined
    assert cmd[-3:] == ["bash", "-c", "echo hi"]
    assert "--privileged" not in cmd


def test_truncate_keeps_head_and_tail():
    out = _truncate("A" * 100 + "B" * 100, 50)
    assert out.startswith("A" * 25) and out.endswith("B" * 25) and "truncated" in out
    assert _truncate("short", 50) == "short"


def test_run_success_and_failure(tmp_path, monkeypatch):
    def fake_run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 3, stdout=b"boom\n")
    monkeypatch.setattr(subprocess, "run", fake_run)
    r = DockerSandbox(tmp_path).run("false")
    assert r.exit_code == 3 and r.output == "boom\n" and not r.timed_out


def test_run_timeout_removes_container(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if cmd[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(cmd, 1, output=b"partial")
        return subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(subprocess, "run", fake_run)
    r = DockerSandbox(tmp_path).run("sleep 999", timeout=1)
    assert r.timed_out and r.output == "partial"
    assert calls[-1][:3] == ["docker", "rm", "-f"]
    assert "TIMEOUT" in r.format(1)


def test_format_and_tools(tmp_path, monkeypatch):
    assert CommandResult(0, "ok").format() == "exit_code: 0\nok"
    seen = []

    def fake_run(self, command, timeout=None):
        seen.append(command)
        return CommandResult(0, "fine")
    monkeypatch.setattr(DockerSandbox, "run", fake_run)
    reg = ToolRegistry(build_sandbox_tools(DockerSandbox(tmp_path)))
    assert reg.execute("run_command", {"command": "ls"}).startswith("exit_code: 0")
    reg.execute("run_tests", {})
    reg.execute("run_tests", {"args": "-k email"})
    assert seen[0] == "ls"
    assert seen[1].endswith("-p no:cacheprovider") and seen[2].endswith("-k email")


# ---------- integration tests: need Docker + the built image ----------------
needs_docker = pytest.mark.skipif(
    not DockerSandbox.docker_available(), reason="Docker is not available"
)


@pytest.fixture(scope="module")
def sandbox(tmp_path_factory):
    sb = DockerSandbox(tmp_path_factory.mktemp("ws"), timeout=30)
    sb.ensure_image()
    return sb


@needs_docker
def test_real_run_and_file_visible_on_host(sandbox):
    r = sandbox.run("echo hi > out.txt && cat out.txt")
    assert r.exit_code == 0 and "hi" in r.output
    assert (sandbox.workspace / "out.txt").read_text().strip() == "hi"


@needs_docker
def test_real_network_is_disabled(sandbox):
    r = sandbox.run("python -c \"import urllib.request as u; u.urlopen('http://example.com', timeout=5)\"")
    assert r.exit_code != 0


@needs_docker
def test_real_timeout(sandbox):
    r = sandbox.run("sleep 30", timeout=2)
    assert r.timed_out


@needs_docker
def test_real_pytest_available(sandbox):
    (sandbox.workspace / "test_x.py").write_text("def test_ok():\n    assert 1 + 1 == 2\n")
    r = sandbox.run("python -m pytest -q -p no:cacheprovider")
    assert r.exit_code == 0 and "1 passed" in r.output
