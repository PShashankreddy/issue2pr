"""Test-only helpers. LocalRunner runs commands on THIS machine, unsandboxed.
It exists only so blueprint tests can run without Docker. Never use it in the product."""
import os
import subprocess
import sys

from swe_agent.sandbox.base import CommandResult


class LocalRunner:
    def __init__(self, cwd, timeout=60.0):
        self.cwd = str(cwd)
        self.timeout = timeout

    def run(self, command, timeout=None):
        if command.startswith("python "):
            command = f'"{sys.executable}" ' + command[len("python "):]
        try:
            r = subprocess.run(command, shell=True, cwd=self.cwd, capture_output=True,
                               text=True, timeout=timeout or self.timeout,
                               env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        except subprocess.TimeoutExpired:
            return CommandResult(-1, "", timed_out=True)
        return CommandResult(r.returncode, r.stdout + r.stderr)
