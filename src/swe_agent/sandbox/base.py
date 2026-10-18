"""Types shared by anything that can run commands (Docker sandbox, test fakes)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class CommandResult:
    exit_code: int
    output: str
    timed_out: bool = False

    def format(self, timeout: float | None = None) -> str:
        if self.timed_out:
            head = f"TIMEOUT: command killed after {timeout}s"
        else:
            head = f"exit_code: {self.exit_code}"
        return f"{head}\n{self.output}" if self.output else head


class CommandRunner(Protocol):
    timeout: float

    def run(self, command: str, timeout: float | None = None) -> CommandResult: ...
