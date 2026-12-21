"""Harness helpers for workspace snapshots, diff generation, and delivery records."""

from __future__ import annotations

import difflib
import json
from pathlib import Path

from pilab.core.tools import project_files


def snapshot_workspace(root: Path) -> dict[str, bytes]:
    """Capture a byte snapshot of non-ignored workspace files."""
    root_resolved = root.resolve()
    return {p.relative_to(root_resolved).as_posix(): p.read_bytes() for p in project_files(root_resolved)}


def compute_diff(before: dict[str, bytes], after: dict[str, bytes]) -> tuple[dict[str, list[str]], str]:
    """Compute added, modified, deleted file lists and unified diff text."""
    added: list[str] = []
    modified: list[str] = []
    deleted: list[str] = []
    diff_chunks: list[str] = []

    for rel in sorted(before.keys() | after.keys()):
        old_bytes = before.get(rel)
        new_bytes = after.get(rel)
        if old_bytes == new_bytes:
            continue
        if old_bytes is None:
            added.append(rel)
        elif new_bytes is None:
            deleted.append(rel)
        else:
            modified.append(rel)

        old_lines = (old_bytes or b"").decode("utf-8", errors="replace").splitlines(keepends=True)
        new_lines = (new_bytes or b"").decode("utf-8", errors="replace").splitlines(keepends=True)
        diff_chunks.extend(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"before/{rel}",
                tofile=f"after/{rel}",
            )
        )

    changes = {
        "added": added,
        "modified": modified,
        "deleted": deleted,
        "changed": sorted([*added, *modified, *deleted]),
    }
    return changes, "".join(diff_chunks)


def save_delivery_record(
    workspace: Path,
    before: dict[str, bytes],
    *,
    task: str,
    answer: str,
    status: str,
    checks: list[dict[str, object]],
) -> dict[str, object] | None:
    """Save delivery report and diff under .pilab/ when workspace files changed or checks ran."""
    after = snapshot_workspace(workspace)
    changes, diff_text = compute_diff(before, after)
    if not changes["changed"] and not checks:
        return None

    pilab_dir = workspace / ".pilab"
    pilab_dir.mkdir(parents=True, exist_ok=True)
    record: dict[str, object] = {
        "task": task,
        "status": status,
        "added_files": changes["added"],
        "modified_files": changes["modified"],
        "deleted_files": changes["deleted"],
        "changed_files": changes["changed"],
        "checks": checks,
        "answer": answer,
    }
    (pilab_dir / "changes.diff").write_text(diff_text, encoding="utf-8")
    (pilab_dir / "delivery_report.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return record
