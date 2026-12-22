"""Lab 12-inspired static security scanning and sandbox command policy."""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from pilab.core.tools import project_files, resolve_file

_BLOCKED_COMMAND_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("destructive_root_rm", re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+(/|~|\$HOME)(\s|$)")),
    ("fork_bomb", re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:")),
    ("disk_format", re.compile(r"\b(mkfs(\.\w+)?|dd\s+if=.*of=/dev/)")),
    ("shutdown_host", re.compile(r"\b(shutdown|reboot|halt|poweroff)\b")),
    (
        "secret_exfiltration",
        re.compile(r"(curl|wget|nc).*(api_key|\.env|id_rsa|credentials)", re.IGNORECASE),
    ),
]

_HIGH_RISK_COMMAND_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("remote_pipe_exec", re.compile(r"(curl|wget)\s+[^|]+\|\s*(sh|bash|python)", re.IGNORECASE)),
    ("git_force_push", re.compile(r"\bgit\s+push\b.*(--force|-f)\b")),
    ("git_reset_hard", re.compile(r"\bgit\s+reset\s+--hard\b")),
    ("recursive_delete", re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f\b")),
]

_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("openai_or_dashscope_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    (
        "hardcoded_secret_assignment",
        re.compile(r"""(?i)\b(api_key|secret|password|token)\s*=\s*["'][^"'\s]{12,}["']"""),
    ),
]

_CODE_RISK_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    ("high", "shell_true", re.compile(r"subprocess\.(?:run|Popen|call|check_output)\([^)]*shell\s*=\s*True")),
    ("high", "dynamic_eval", re.compile(r"\b(?:eval|exec)\s*\(")),
    ("high", "unsafe_pickle", re.compile(r"\bpickle\.loads?\s*\(")),
    ("medium", "unsafe_yaml_load", re.compile(r"\byaml\.load\s*\((?!.*SafeLoader)")),
    ("medium", "sql_string_format", re.compile(r"""(?i)(execute|executemany)\s*\(\s*f["'].*SELECT\b""")),
]


@dataclass(frozen=True, slots=True)
class SandboxPolicy:
    """Execution sandbox mode and backend detection."""

    mode: str = "workspace-write"

    @staticmethod
    def detect_backend() -> str:
        if os.name != "nt" and shutil.which("bwrap"):
            return "bwrap"
        if shutil.which("docker"):
            return "docker-available"
        return "policy"


def scan_command(command: str, *, strict: bool = False) -> dict[str, object]:
    """Classify shell command risk and indicate whether execution should be blocked."""
    findings: list[dict[str, str]] = []
    for rule, pattern in _BLOCKED_COMMAND_RULES:
        if pattern.search(command):
            findings.append({"severity": "blocked", "rule": rule})
    for rule, pattern in _HIGH_RISK_COMMAND_RULES:
        if pattern.search(command):
            findings.append({"severity": "high", "rule": rule})

    severities = {f["severity"] for f in findings}
    if "blocked" in severities or (strict and "high" in severities):
        decision = "block"
    elif "high" in severities:
        decision = "warn"
    else:
        decision = "allow"

    return {
        "decision": decision,
        "findings": findings,
    }


def _scan_goto_fail(text: str, rel_path: str) -> list[dict[str, object]]:
    """Detect consecutive duplicate `goto fail;` lines (Lab 12 CVE-2014-1266 pattern)."""
    findings: list[dict[str, object]] = []
    lines = text.splitlines()
    for idx in range(len(lines) - 1):
        curr = lines[idx].strip()
        nxt = lines[idx + 1].strip()
        if curr.startswith("goto ") and curr.endswith(";") and curr == nxt:
            findings.append(
                {
                    "path": rel_path,
                    "line": idx + 2,
                    "severity": "critical",
                    "rule": "duplicate_goto_fail",
                    "snippet": nxt,
                }
            )
    return findings


def scan_path(root: Path, path: str | None = None) -> dict[str, object]:
    """Run static security checks on a single file or entire workspace."""
    root_resolved = root.resolve()
    if path:
        target = resolve_file(root_resolved, path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {path}")
        targets = [target] if target.is_file() else project_files(target)
    else:
        targets = project_files(root_resolved)

    findings: list[dict[str, object]] = []
    scanned_files = 0

    for file_path in targets:
        if file_path.suffix.lower() not in {".py", ".js", ".ts", ".c", ".cpp", ".h", ".sh", ".env", ".json"}:
            continue
        try:
            text = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        scanned_files += 1
        rel = file_path.relative_to(root_resolved).as_posix()

        for line_no, line in enumerate(text.splitlines(), start=1):
            for rule, pattern in _SECRET_PATTERNS:
                if pattern.search(line):
                    findings.append(
                        {
                            "path": rel,
                            "line": line_no,
                            "severity": "critical",
                            "rule": rule,
                            "snippet": line.strip()[:100],
                        }
                    )
            if file_path.suffix.lower() in {".py", ".js", ".ts"}:
                for severity, rule, pattern in _CODE_RISK_PATTERNS:
                    if pattern.search(line):
                        findings.append(
                            {
                                "path": rel,
                                "line": line_no,
                                "severity": severity,
                                "rule": rule,
                                "snippet": line.strip()[:100],
                            }
                        )

        if file_path.suffix.lower() in {".c", ".cpp", ".h"}:
            findings.extend(_scan_goto_fail(text, rel))

    return {
        "scanned_files": scanned_files,
        "findings": findings[:50],
        "total_findings": len(findings),
        "truncated": len(findings) > 50,
    }
