# Image the agent's commands run in. Built once, reused for every command.
FROM python:3.12-slim

RUN pip install --no-cache-dir "pytest>=8,<10" \
    && useradd -m -u 1000 agent

# Run as a non-root user.
USER agent
WORKDIR /workspace
