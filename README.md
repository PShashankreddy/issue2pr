# swe-agent

Autonomous software-engineering agent: GitHub issue in, validated pull request out.
Built phase by phase. Currently: **Phase 2** (agent loop, file tools, Docker sandbox, blueprint with test-and-repair loop).

## Setup (Windows, from D:\swe-agent)

    python -m venv .venv
    .venv\Scripts\activate
    pip install -e ".[dev]"
    copy .env.example .env      # then edit .env and add your key

## Run the tests (offline, no API key needed)

    pytest

## Run the offline demo (scripted fake model)

    python -m swe_agent.cli --client fake

## Run against Gemini

    python -m swe_agent.cli --client gemini --task "Fix the bug in calc.py so add() returns the sum"

## Phase 1: Docker sandbox

Requires Docker Desktop running. The first run builds the sandbox image (needs internet once).

    python -m swe_agent.cli --client fake --sandbox

Each command runs in a throwaway container: no network, 512 MB RAM, 1 CPU, 256 processes,
all capabilities dropped, non-root user, only `workspace/` mounted, killed after 60 s.

## Phase 2: blueprint (test-and-repair loop)

    python -m swe_agent.cli --client fake --sandbox --blueprint

Flow: baseline tests -> agent implements -> the *code* runs the tests -> on failure the agent
gets the failure output and repairs (max 3 times) -> pass, or stop and hand off to a human.
Hard caps on total tokens and time. Modifying/deleting existing tests is reported as a warning.
