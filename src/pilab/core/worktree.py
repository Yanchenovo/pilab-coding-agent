"""Git worktree isolation manager with graceful fallback for non-git workspaces."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class WorktreeHandle:
    worktree_id: str
    branch: str
    path: Path
    isolated: bool
    reason: str | None = None


def _run_git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _slugify(label: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", label.strip()).strip("-").lower()
    return cleaned[:32] or "task"


class WorktreeManager:
    """Create, inspect, merge, and clean up isolated git worktrees under .pilab/worktrees."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace.resolve()
        self.root = self.workspace / ".pilab" / "worktrees"
        self._handles: dict[str, WorktreeHandle] = {}

    def is_git_repo(self) -> bool:
        proc = _run_git(["rev-parse", "--is-inside-work-tree"], self.workspace)
        return proc.returncode == 0 and proc.stdout.strip() == "true"

    def has_commits(self) -> bool:
        proc = _run_git(["rev-parse", "--verify", "HEAD"], self.workspace)
        return proc.returncode == 0

    def create(self, label: str) -> WorktreeHandle:
        """Create a new isolated worktree, or return a non-isolated handle if git is unavailable."""
        slug = _slugify(label)
        if not self.is_git_repo():
            return WorktreeHandle(
                worktree_id=slug,
                branch="",
                path=self.workspace,
                isolated=False,
                reason="workspace is not a git repository",
            )
        if not self.has_commits():
            return WorktreeHandle(
                worktree_id=slug,
                branch="",
                path=self.workspace,
                isolated=False,
                reason="git repository has no commits yet",
            )

        self.root.mkdir(parents=True, exist_ok=True)
        worktree_id = slug
        suffix = 1
        while (self.root / worktree_id).exists() or worktree_id in self._handles:
            suffix += 1
            worktree_id = f"{slug}-{suffix}"

        branch = f"pilab/{worktree_id}"
        wt_path = self.root / worktree_id
        proc = _run_git(["worktree", "add", "-b", branch, str(wt_path), "HEAD"], self.workspace)
        if proc.returncode != 0:
            return WorktreeHandle(
                worktree_id=worktree_id,
                branch="",
                path=self.workspace,
                isolated=False,
                reason=proc.stderr.strip() or "git worktree add failed",
            )

        handle = WorktreeHandle(worktree_id=worktree_id, branch=branch, path=wt_path, isolated=True)
        self._handles[worktree_id] = handle
        return handle

    def diff(self, worktree_id: str) -> str:
        """Return unified diff of tracked and staged changes inside an isolated worktree."""
        handle = self._handles.get(worktree_id)
        if handle is None or not handle.isolated or not handle.path.exists():
            return ""
        proc = _run_git(["diff", "HEAD"], handle.path)
        return proc.stdout if proc.returncode == 0 else ""

    def list_worktrees(self) -> list[dict[str, object]]:
        return [
            {
                "worktree_id": h.worktree_id,
                "branch": h.branch,
                "path": str(h.path),
                "isolated": h.isolated,
            }
            for h in self._handles.values()
        ]

    def cleanup(self, worktree_id: str, *, delete_branch: bool = True) -> bool:
        """Remove an isolated worktree and optionally delete its temporary branch."""
        handle = self._handles.pop(worktree_id, None)
        if handle is None or not handle.isolated:
            return False
        proc = _run_git(["worktree", "remove", "--force", str(handle.path)], self.workspace)
        if delete_branch and handle.branch:
            _run_git(["branch", "-D", handle.branch], self.workspace)
        return proc.returncode == 0

    def cleanup_all(self, *, delete_branch: bool = True) -> None:
        for worktree_id in list(self._handles.keys()):
            self.cleanup(worktree_id, delete_branch=delete_branch)
