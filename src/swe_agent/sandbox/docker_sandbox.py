"""Run shell commands inside a locked-down, throwaway Docker container.

Each command gets its own container (`docker run --rm`):
  - no network
  - capped memory, CPUs and process count
  - all Linux capabilities dropped, no privilege escalation
  - non-root user
  - only the workspace folder is mounted (at /workspace)
  - killed after a timeout

We call the `docker` CLI directly (no extra Python dependency).
"""
from __future__ import annotations

import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

DEFAULT_IMAGE = "swe-agent-sandbox:latest"
DEFAULT_DOCKERFILE_DIR = Path(__file__).resolve().parents[3] / "docker"
DEFAULT_DOCKERFILE = "sandbox.Dockerfile"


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


def _truncate(text: str, limit: int) -> str:
    """Keep the start and the end; pytest puts the useful part last."""
    if len(text) <= limit:
        return text
    half = limit // 2
    cut = len(text) - 2 * half
    return f"{text[:half]}\n... [{cut} characters truncated] ...\n{text[-half:]}"


def _to_text(data: object) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return str(data)


class DockerSandbox:
    def __init__(
        self,
        workspace: str | Path,
        image: str = DEFAULT_IMAGE,
        memory: str = "512m",
        cpus: str = "1.0",
        pids_limit: int = 256,
        network: str = "none",
        timeout: float = 60.0,
        max_output_chars: int = 10_000,
    ):
        self.workspace = Path(workspace).resolve()
        self.image = image
        self.memory = memory
        self.cpus = cpus
        self.pids_limit = pids_limit
        self.network = network
        self.timeout = timeout
        self.max_output_chars = max_output_chars

    # ---- docker availability / image ---------------------------------------
    @staticmethod
    def docker_available() -> bool:
        try:
            r = subprocess.run(["docker", "info"], capture_output=True, timeout=20)
            return r.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False

    def image_exists(self) -> bool:
        r = subprocess.run(["docker", "image", "inspect", self.image], capture_output=True)
        return r.returncode == 0

    def ensure_image(
        self, dockerfile_dir: Path = DEFAULT_DOCKERFILE_DIR, dockerfile: str = DEFAULT_DOCKERFILE
    ) -> None:
        """Build the sandbox image if it doesn't exist yet (needs internet once)."""
        if self.image_exists():
            return
        r = subprocess.run(
            ["docker", "build", "-t", self.image, "-f", str(Path(dockerfile_dir) / dockerfile),
             str(dockerfile_dir)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if r.returncode != 0:
            raise RuntimeError(f"docker build failed:\n{r.stdout}\n{r.stderr}")

    # ---- running commands --------------------------------------------------
    def _build_cmd(self, command: str, name: str) -> list[str]:
        return [
            "docker", "run", "--rm",
            "--name", name,
            "--network", self.network,
            "--memory", self.memory,
            "--memory-swap", self.memory,  # no swap: hitting the cap kills the process
            "--cpus", self.cpus,
            "--pids-limit", str(self.pids_limit),
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--mount", f"type=bind,source={self.workspace},target=/workspace",
            "-w", "/workspace",
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            self.image,
            "bash", "-c", command,
        ]

    def run(self, command: str, timeout: float | None = None) -> CommandResult:
        timeout = self.timeout if timeout is None else timeout
        name = f"swe-agent-{uuid.uuid4().hex[:10]}"
        try:
            r = subprocess.run(
                self._build_cmd(command, name),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as e:
            # The docker client was killed, but the container may still be running.
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)
            partial = _truncate(_to_text(e.output), self.max_output_chars)
            return CommandResult(exit_code=-1, output=partial, timed_out=True)
        return CommandResult(
            exit_code=r.returncode,
            output=_truncate(_to_text(r.stdout), self.max_output_chars),
        )
