"""Composition root kept stable while coursework modules are integrated."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from pilab_support.llm import LiteLLMBackend

from pilab.core import Agent


@dataclass(frozen=True, slots=True)
class AppConfig:
    cwd: Path
    model: str
    api_key: str | None = None
    api_base: str | None = None
    provider: str | None = None
    session: Path | None = None
    skill: list[str] = field(default_factory=list)
    context_limit: int = 32000
    output_reserve: int = 4000
    compact_at: int = 20000
    mcp_url: str | None = None
    trace: Path | None = None
    sandbox_mode: str = "workspace-write"
    use_worktree: bool = False


def create_agent(config: AppConfig) -> Agent:
    cwd = config.cwd.resolve()
    if not cwd.is_dir():
        raise ValueError(f"Workspace is not a directory: {cwd}")
    api_key = config.api_key or os.getenv("PILAB_API_KEY") or os.getenv("ROUTER_API_KEY")
    api_base = config.api_base or os.getenv("PILAB_API_BASE")
    model = config.model or os.getenv("PILAB_MODEL", "qwen3.8-flash")
    return Agent(
        backend=LiteLLMBackend(
            model,
            api_key=api_key,
            api_base=api_base,
            provider=config.provider,
            max_tokens=config.output_reserve,
        ),
        system_prompt=f"You are a coding assistant. The current working directory is {cwd}.",
        workspace=cwd,
        session_path=config.session,
        skills=config.skill,
        context_limit=config.context_limit,
        output_reserve=config.output_reserve,
        compact_at=config.compact_at,
        mcp_url=config.mcp_url,
        trace_path=config.trace,
        sandbox_mode=config.sandbox_mode,
        use_worktree=config.use_worktree,
    )
