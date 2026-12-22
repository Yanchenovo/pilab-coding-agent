"""Deterministic tests for PiLab Harness v0.2.0 upgrades."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from pilab_support.messages import AssistantMessage, ToolCall

from pilab.core.agent import Agent
from pilab.core.safety import SandboxPolicy, scan_command, scan_path
from pilab.core.symbols import find_symbol, outline_file
from pilab.core.tools import dispatch_tool_call, run_bash, search_code
from pilab.core.tracing import export_trace_html, load_trace, summarize_trace
from pilab.core.worktree import WorktreeManager


def test_search_code_reports_engine(tmp_path: Path) -> None:
    (tmp_path / "sample.py").write_text("def greet():\n    return 'hello world'\n", encoding="utf-8")
    res = search_code("hello world", tmp_path)
    assert res["total_matches"] == 1
    assert res["engine"] in {"ripgrep", "python"}
    assert res["matches"][0]["path"] == "sample.py"
    assert res["matches"][0]["line"] == 2


def test_symbols_outline_and_find(tmp_path: Path) -> None:
    (tmp_path / "mod.py").write_text(
        "class Greeter:\n    def hello(self, name: str) -> str:\n        return f'hi {name}'\n\n"
        "def helper():\n    return 1\n",
        encoding="utf-8",
    )
    (tmp_path / "app.ts").write_text(
        "export interface Config { host: string }\nexport function startServer() {}\n",
        encoding="utf-8",
    )

    py_out = outline_file("mod.py", tmp_path)
    assert py_out["engine"] in {"tree-sitter", "ast"}
    names = [s["qualified_name"] for s in py_out["symbols"]]
    assert "Greeter" in names
    assert "Greeter.hello" in names
    assert "helper" in names

    ts_out = outline_file("app.ts", tmp_path)
    assert ts_out["engine"] == "regex"
    assert {s["name"] for s in ts_out["symbols"]} == {"Config", "startServer"}

    found = find_symbol("hello", tmp_path, kind="method")
    assert found["total"] == 1
    assert found["matches"][0]["path"] == "mod.py"


def test_trace_attribution_and_html_export(tmp_path: Path) -> None:
    assert summarize_trace([]) == {
        "model_calls": 0,
        "total_tokens": 0,
        "workers": {},
        "elapsed_s": 0.0,
        "accepted": None,
        "first_stop": None,
        "attribution": None,
    }

    worker_fail = [
        {"time_s": 0.1, "event": "model_start", "task_id": "w1", "call_number": 1},
        {"time_s": 0.5, "event": "worker_end", "task_id": "w1", "status": "timed_out"},
        {"time_s": 0.6, "event": "decision", "task_id": "parent", "accepted": False, "checks": []},
    ]
    summary = summarize_trace(worker_fail)
    assert summary["total_tokens"] is None
    assert summary["first_stop"] == "worker:w1:timed_out"
    assert summary["attribution"] == "execution"

    merge_fail = [
        {"time_s": 0.1, "event": "model_start", "task_id": "p", "call_number": 1},
        {"time_s": 0.2, "event": "model_end", "task_id": "p", "call_number": 1, "total_tokens": 42},
        {"time_s": 0.3, "event": "stale_result_rejected", "task_id": "p"},
        {"time_s": 0.4, "event": "decision", "task_id": "p", "accepted": False},
    ]
    assert summarize_trace(merge_fail)["attribution"] == "decomposition"

    check_fail = [
        {"time_s": 0.1, "event": "model_start", "task_id": "p", "call_number": 1},
        {"time_s": 0.2, "event": "model_end", "task_id": "p", "call_number": 1, "total_tokens": 50},
        {
            "time_s": 0.3,
            "event": "decision",
            "task_id": "p",
            "accepted": False,
            "checks": [{"name": "lint", "passed": True}, {"name": "pytest", "passed": False}],
        },
    ]
    cs = summarize_trace(check_fail)
    assert cs["total_tokens"] == 50
    assert cs["first_stop"] == "checks:pytest"
    assert cs["attribution"] == "verification"

    trace_path = tmp_path / "trace.jsonl"
    trace_path.write_text("\n".join(json.dumps(e) for e in check_fail) + "\n", encoding="utf-8")
    loaded = load_trace(trace_path)
    assert len(loaded) == 3
    html_path = export_trace_html(trace_path, tmp_path / "viewer.html")
    content = html_path.read_text(encoding="utf-8")
    assert "window.__EMBEDDED_TRACE__" in content
    assert "checks:pytest" in content or "pytest" in content


def test_worktree_non_git_and_git_repo(tmp_path: Path) -> None:
    non_git = tmp_path / "plain"
    non_git.mkdir()
    mgr_plain = WorktreeManager(non_git)
    handle = mgr_plain.create("agent-1")
    assert handle.isolated is False
    assert handle.path == non_git.resolve()

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)
    (repo / "a.txt").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    mgr = WorktreeManager(repo)
    wt = mgr.create("subagent-1")
    assert wt.isolated is True
    assert wt.path.is_dir()
    (wt.path / "a.txt").write_text("changed\n", encoding="utf-8")
    assert (repo / "a.txt").read_text(encoding="utf-8") == "base\n"
    diff = mgr.diff(wt.worktree_id)
    assert "-base" in diff and "+changed" in diff
    assert mgr.cleanup(wt.worktree_id) is True
    assert not wt.path.exists()


def test_safety_command_and_static_scan(tmp_path: Path) -> None:
    assert SandboxPolicy.detect_backend() in {"bwrap", "docker-available", "policy"}
    assert scan_command("rm -rf /")["decision"] == "block"
    assert scan_command("git push --force")["decision"] == "warn"
    assert scan_command("git push --force", strict=True)["decision"] == "block"
    assert scan_command("echo ok")["decision"] == "allow"

    blocked = run_bash("rm -rf /", tmp_path)
    assert blocked["exit_code"] == 126
    assert "error" in blocked

    ro = run_bash("echo hi", tmp_path, sandbox_mode="read-only")
    assert ro["exit_code"] == 126

    (tmp_path / "bad.py").write_text(
        "import subprocess\nsubprocess.run('ls', shell=True)\n", encoding="utf-8"
    )
    (tmp_path / "tls.c").write_text(
        "int verify() {\n    goto fail;\n    goto fail;\nfail:\n    return 0;\n}\n",
        encoding="utf-8",
    )
    report = scan_path(tmp_path)
    rules = {f["rule"] for f in report["findings"]}
    assert "shell_true" in rules
    assert "duplicate_goto_fail" in rules


class _MockBackend:
    def __init__(self, responses: list[AssistantMessage]) -> None:
        self._responses = list(responses)

    def complete(self, messages, tools, system_prompt):
        return self._responses.pop(0)


def test_agent_emits_trace_and_dispatches_v2_tools(tmp_path: Path) -> None:
    (tmp_path / "demo.py").write_text("def compute(x):\n    return x + 1\n", encoding="utf-8")
    trace_file = tmp_path / ".pilab" / "trace.jsonl"
    backend = _MockBackend(
        [
            AssistantMessage(
                content="",
                tool_calls=[ToolCall(id="c1", name="outline", arguments={"path": "demo.py"})],
            ),
            AssistantMessage(content="Found compute.", tool_calls=[]),
        ]
    )
    agent = Agent(backend=backend, system_prompt="Test", workspace=tmp_path, trace_path=trace_file)
    try:
        result = agent.run("Inspect demo.py")
    finally:
        agent.close()

    assert result.status == "complete"
    assert trace_file.is_file()
    events = load_trace(trace_file)
    kinds = [e["event"] for e in events]
    assert "model_start" in kinds
    assert "model_end" in kinds
    assert "tool_call" in kinds
    assert "tool_result" in kinds
    assert "decision" in kinds
    assert summarize_trace(events)["accepted"] is True

    res, is_err = dispatch_tool_call(
        {"name": "security_scan", "arguments": {"path": "demo.py"}},
        tmp_path,
        mode="plan",
    )
    assert is_err is False
    assert res["scanned_files"] == 1
