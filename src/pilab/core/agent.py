"""Agent implementation with repository tools, MCP, subagents, planning, memory, and context."""

from __future__ import annotations

import contextlib
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from typing import ClassVar

from pilab_support.display import Display
from pilab_support.llm import ModelBackend
from pilab_support.messages import AssistantMessage, Message, ToolCall, ToolMessage, UserMessage
from pilab_support.results import RunResult

from pilab.core.context import SAFETY_MARGIN, compact_history, count_tokens
from pilab.core.harness import save_delivery_record, snapshot_workspace
from pilab.core.mcp_client import MCPManager
from pilab.core.memory import build_system_prompt
from pilab.core.safety import SandboxPolicy
from pilab.core.session import (
    append_checkpoint_to_session,
    append_message_to_session,
    init_session,
)
from pilab.core.subagents import (
    SUBAGENT_TOOL_NAMES,
    SubagentManager,
    build_subagent_tools,
)
from pilab.core.tools import (
    LOCAL_TOOL_NAMES,
    build_tools,
    dispatch_tool_call,
    read_only_tools,
)
from pilab.core.tracing import TraceRecorder
from pilab.core.worktree import WorktreeManager


class Agent:
    """A coding agent with repository tools, MCP integration, subagents, planning, and compaction."""

    slash_commands: ClassVar[dict[str, str]] = {
        "/plan": "Read files and propose a plan: /plan PATH",
        "/execute": "Run the reviewed plan: /execute --approve",
        "/revise": "Plan for a changed requirement: /revise PATH",
    }

    def __init__(
        self,
        backend: ModelBackend,
        system_prompt: str,
        *,
        messages: Sequence[Message] = (),
        workspace: Path | str | None = None,
        max_turns: int = 30,
        max_repeated_calls: int = 4,
        tools: Sequence[dict[str, object]] | None = None,
        session_path: Path | str | None = None,
        skills: list[str] | None = None,
        context_limit: int = 32000,
        output_reserve: int = 4000,
        compact_at: int = 20000,
        mcp_url: str | None = None,
        allow_subagents: bool = True,
        read_only: bool = False,
        trace_path: Path | str | None = None,
        sandbox_mode: str = "workspace-write",
        use_worktree: bool = False,
    ) -> None:
        self.backend = backend
        self.base_system_prompt = system_prompt
        self.workspace = Path(workspace).resolve() if workspace is not None else Path.cwd().resolve()
        self.display = Display()
        self.max_turns = max_turns
        self.max_repeated_calls = max_repeated_calls
        self.tools_override = list(tools) if tools is not None else None

        self.session_path = Path(session_path).resolve() if session_path is not None else None
        self.skills = list(skills) if skills is not None else []
        self.context_limit = context_limit
        self.output_reserve = output_reserve
        self.compact_at = compact_at
        self.hard_budget = max(self.context_limit - self.output_reserve - SAFETY_MARGIN, 1000)
        self.default_mode = "read_only" if read_only else "execute"
        self.mode: str = self.default_mode
        self.sandbox = SandboxPolicy(mode=sandbox_mode)
        self.trace_path = Path(trace_path).resolve() if trace_path is not None else None
        self.trace = TraceRecorder(self.trace_path)
        self.worktree_manager = WorktreeManager(self.workspace)
        self.use_worktree = use_worktree
        self.telemetry: list[dict[str, object]] = []

        reserved = LOCAL_TOOL_NAMES | SUBAGENT_TOOL_NAMES
        self.mcp: MCPManager | None = MCPManager(mcp_url, reserved_names=reserved) if mcp_url else None
        if self.mcp is not None and not self.mcp.connected and self.mcp.connection_error:
            sys.stderr.write(f"[MCP] {self.mcp.connection_error}\n")

        self.subagents: SubagentManager | None = (
            SubagentManager(
                backend=self.backend,
                workspace=self.workspace,
                get_parent_mode=lambda: self.mode,
                get_permitted_tools=lambda: self._non_subagent_tool_map(self.mode),
                execute_non_subagent_tool=self._dispatch_non_subagent_tool,
                trace=self.trace,
                worktree_manager=self.worktree_manager,
                default_isolate=self.use_worktree,
            )
            if allow_subagents
            else None
        )

        # Restore session if session_path provided
        if self.session_path:
            restored = init_session(self.session_path, self.workspace)
            self.messages = restored if restored else list(messages)
        else:
            self.messages = list(messages)

    def _non_subagent_tool_map(self, mode: str) -> dict[str, dict[str, object]]:
        if self.tools_override is not None:
            result: dict[str, dict[str, object]] = {}
            for item in self.tools_override:
                fn = item.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                    name = fn["name"]
                    if name not in SUBAGENT_TOOL_NAMES:
                        result[name] = item
            return result

        tools_list = build_tools() if mode == "execute" else read_only_tools()
        if self.mcp is not None and self.mcp.connected:
            tools_list.extend(self.mcp.tool_definitions())

        tool_map: dict[str, dict[str, object]] = {}
        for item in tools_list:
            fn = item.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                tool_map[fn["name"]] = item
        return tool_map

    def _get_active_tools(self) -> list[dict[str, object]]:
        if self.tools_override is not None:
            return list(self.tools_override)
        tools_list = list(self._non_subagent_tool_map(self.mode).values())
        if self.subagents is not None:
            tools_list.extend(build_subagent_tools())
        return tools_list

    def _get_system_prompt(self, planning: bool = False, execution: bool = False) -> str:
        extra: list[str] = []
        if self.mode == "execute" and not planning:
            extra.append(
                "Repository Harness Guidelines:\n"
                "- Inspect existing files with find_files, search_code, and read before editing.\n"
                "- Use edit for targeted replacements and write only to create or replace a file.\n"
                "- Modify only files permitted by the task; keep unrelated files and data unchanged.\n"
                "- Run verification commands via bash before and after edits to confirm both new "
                "and preserved behavior. Report each check's command, exit status, and output."
            )
        if self.mcp is not None:
            mcp_note = self.mcp.prompt_summary()
            if mcp_note:
                extra.append(mcp_note)
        if self.subagents is not None:
            extra.append(
                "Subagent Delegation:\n"
                "- Use spawn_subagent, get_subagent_result, steer_subagent, cancel_subagent, resume, and "
                "send_message when parallel or isolated child work is requested or helpful.\n"
                "- List exact allowed tool names in spawn_subagent(task, tools=[...]).\n"
                "- For simple single-file tasks, use your direct tools without unnecessary subagents."
            )
        return build_system_prompt(
            workspace=self.workspace,
            base_prompt=self.base_system_prompt,
            active_skills=self.skills,
            planning=planning,
            execution=execution,
            extra_sections=extra,
        )

    def _append_message(self, message: Message) -> None:
        self.messages.append(message)
        if self.session_path:
            append_message_to_session(self.session_path, message)

    def _record_metric(self, entry: dict[str, object]) -> None:
        self.telemetry.append(entry)
        try:
            if self.workspace.is_dir():
                metrics_path = self.workspace / ".pilab" / "metrics.jsonl"
                metrics_path.parent.mkdir(parents=True, exist_ok=True)
                with metrics_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _safe_display_assistant(self, assistant: AssistantMessage) -> None:
        with contextlib.suppress(Exception):
            self.display.assistant(assistant)

    def _safe_display_tool_call(self, call: ToolCall) -> None:
        with contextlib.suppress(Exception):
            self.display.tool_call(call)

    def _safe_display_tool_result(self, tool_msg: ToolMessage) -> None:
        with contextlib.suppress(Exception):
            self.display.tool_result(tool_msg)

    def _dispatch_non_subagent_tool(
        self,
        call: ToolCall,
        mode: str,
        allowed_names: set[str] | None,
    ) -> tuple[dict[str, object], bool]:
        if allowed_names is not None and call.name not in allowed_names:
            return {"error": f"Tool '{call.name}' is not permitted for this agent."}, True
        if self.mcp is not None and self.mcp.handles_tool(call.name):
            return self.mcp.dispatch(call)
        return dispatch_tool_call(
            call,
            self.workspace,
            mode=mode,
            allowed_names=allowed_names,
            sandbox_mode=self.sandbox.mode,
        )

    def _dispatch_tool(self, call: ToolCall) -> tuple[dict[str, object], bool]:
        if self.tools_override is not None:
            allowed_override = {
                fn["name"]
                for item in self.tools_override
                for fn in [item.get("function")]
                if isinstance(fn, dict) and isinstance(fn.get("name"), str)
            }
        else:
            allowed_override = None

        if self.subagents is not None and call.name in SUBAGENT_TOOL_NAMES:
            if allowed_override is not None and call.name not in allowed_override:
                return {"error": f"Tool '{call.name}' is not permitted."}, True
            return self.subagents.dispatch(call)

        return self._dispatch_non_subagent_tool(call, self.mode, allowed_override)

    def run(self, prompt: str) -> RunResult:
        """Entry point for commands, interactive inputs, and batch tasks."""
        trimmed = prompt.strip()
        cmd = trimmed.split()[0] if trimmed else ""

        for slash_cmd in ("/plan", "/execute", "/revise"):
            if trimmed.startswith(slash_cmd):
                cmd = slash_cmd
                break
            name = slash_cmd[1:]
            pattern = rf"^(?:[A-Za-z]:)?[\\/].*?[\\/]{name}(?:\s+(.*))?$"
            match = re.match(pattern, trimmed)
            if match:
                rest = match.group(1) or ""
                trimmed = f"{slash_cmd} {rest}".strip()
                cmd = slash_cmd
                break

        if cmd == "/plan":
            return self._handle_plan(trimmed)
        if cmd == "/execute":
            return self._handle_execute(trimmed)
        if cmd == "/revise":
            return self._handle_revise(trimmed)

        self.mode = self.default_mode
        before = snapshot_workspace(self.workspace) if self.mode == "execute" else None
        result, checks = self._run_loop_with_checks(prompt, planning=False, execution=False)
        if before is not None:
            save_delivery_record(
                self.workspace,
                before,
                task=prompt,
                answer=result.answer,
                status=result.status,
                checks=checks,
            )
        return result

    def _resolve_command_path(self, path_str: str) -> Path | None:
        target = Path(path_str)
        if target.is_file():
            return target
        if (Path.cwd() / path_str).is_file():
            return Path.cwd() / path_str
        if (self.workspace / path_str).is_file():
            return self.workspace / path_str
        return None

    def _handle_plan(self, prompt: str) -> RunResult:
        parts = prompt.split(maxsplit=1)
        if len(parts) < 2:
            return RunResult(
                status="error",
                error="Usage: /plan PATH",
                answer="Please specify the task file path, e.g., /plan examples/assignment2/task.md",
            )
        path_str = parts[1].strip()
        target = self._resolve_command_path(path_str)
        if target is None:
            return RunResult(status="error", error=f"Task file not found: {path_str}")

        task_content = target.read_text(encoding="utf-8")
        pilab_dir = self.workspace / ".pilab"
        pilab_dir.mkdir(parents=True, exist_ok=True)
        (pilab_dir / "task.md").write_text(task_content, encoding="utf-8")

        user_content = (
            f"Task:\n{task_content}\n\n"
            "Investigate the project files using read-only tools and propose an implementation plan.\n"
            "Do not modify files or execute commands. Wait for user approval."
        )

        self.mode = "plan"
        try:
            result = self._run_loop(user_content, planning=True, execution=False)
            if result.status == "complete" and result.answer:
                (pilab_dir / "plan.md").write_text(result.answer, encoding="utf-8")
            return result
        finally:
            self.mode = self.default_mode

    def _handle_execute(self, prompt: str) -> RunResult:
        args = prompt.split()[1:]
        if "--approve" not in args:
            return RunResult(
                answer=(
                    "Execution refused: requires explicit '--approve' flag. "
                    "Review the plan and run '/execute --approve' to execute."
                ),
                status="complete",
                model_calls=0,
                tool_calls=0,
            )

        pilab_dir = self.workspace / ".pilab"
        plan_file = pilab_dir / "plan.md"
        task_file = pilab_dir / "task.md"

        if not plan_file.is_file():
            return RunResult(
                answer="No reviewed plan found at .pilab/plan.md. Propose a plan with '/plan PATH' first.",
                status="error",
                error="No plan found",
                model_calls=0,
                tool_calls=0,
            )

        plan_content = plan_file.read_text(encoding="utf-8")
        task_content = task_file.read_text(encoding="utf-8") if task_file.is_file() else ""

        user_content = (
            f"Implement the approved plan using the current project files.\n\n"
            f"Task:\n{task_content}\n\n"
            f"Approved Plan:\n{plan_content}\n\n"
            "Implement the changes and run the planned checks to verify results."
        )

        before = snapshot_workspace(self.workspace)
        self.mode = "execute"
        try:
            result, checks = self._run_loop_with_checks(user_content, planning=False, execution=True)
            report = {
                "task": task_content,
                "plan": plan_content,
                "answer": result.answer,
                "status": result.status,
            }
            (pilab_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            save_delivery_record(
                self.workspace,
                before,
                task=task_content or user_content,
                answer=result.answer,
                status=result.status,
                checks=checks,
            )
            return result
        finally:
            self.mode = self.default_mode

    def _handle_revise(self, prompt: str) -> RunResult:
        parts = prompt.split(maxsplit=1)
        if len(parts) < 2:
            return RunResult(
                status="error",
                error="Usage: /revise PATH",
                answer="Please specify the requirement path, e.g., /revise examples/assignment2/change.md",
            )
        path_str = parts[1].strip()
        target = self._resolve_command_path(path_str)
        if target is None:
            return RunResult(status="error", error=f"Change file not found: {path_str}")

        change_content = target.read_text(encoding="utf-8")
        pilab_dir = self.workspace / ".pilab"
        pilab_dir.mkdir(parents=True, exist_ok=True)
        (pilab_dir / "change.md").write_text(change_content, encoding="utf-8")

        old_plan = (
            (pilab_dir / "plan.md").read_text(encoding="utf-8")
            if (pilab_dir / "plan.md").is_file()
            else "None"
        )
        old_report = (
            (pilab_dir / "report.json").read_text(encoding="utf-8")
            if (pilab_dir / "report.json").is_file()
            else "None"
        )

        user_content = (
            f"New Requirement (overrides conflicting old requirements):\n{change_content}\n\n"
            f"Old Plan:\n{old_plan}\n\n"
            f"Previous Execution Report (historical evidence):\n{old_report}\n\n"
            "Please read the current files and revise the plan. "
            "Do not modify files or run commands. "
            "Produce a revised plan with updated implementation steps and checks."
        )

        self.mode = "plan"
        try:
            result = self._run_loop(user_content, planning=True, execution=False)
            if result.status == "complete" and result.answer:
                (pilab_dir / "plan.md").write_text(result.answer, encoding="utf-8")
            return result
        finally:
            self.mode = self.default_mode

    def _run_loop(self, user_content: str, planning: bool = False, execution: bool = False) -> RunResult:
        result, _ = self._run_loop_with_checks(user_content, planning=planning, execution=execution)
        return result

    def _run_loop_with_checks(
        self,
        user_content: str,
        planning: bool = False,
        execution: bool = False,
    ) -> tuple[RunResult, list[dict[str, object]]]:
        user_msg = UserMessage(content=user_content)
        self._append_message(user_msg)

        model_calls = 0
        tool_calls_count = 0
        last_call_sig: tuple[str, str] | None = None
        consecutive_repeated = 0
        last_assistant_content = ""
        recorded_checks: list[dict[str, object]] = []

        active_tools = self._get_active_tools()

        while model_calls < self.max_turns:
            current_system = self._get_system_prompt(planning=planning, execution=execution)

            # Check context budget
            token_count = count_tokens(self.messages, active_tools, current_system)
            if token_count >= self.compact_at:
                self.compact()
                token_count = count_tokens(self.messages, active_tools, current_system)
                if token_count > self.hard_budget:
                    return (
                        RunResult(
                            answer=last_assistant_content,
                            status="error",
                            model_calls=model_calls,
                            tool_calls=tool_calls_count,
                            error=(
                                f"Hard input budget exceeded ({token_count} > {self.hard_budget}) "
                                "even after compaction."
                            ),
                        ),
                        recorded_checks,
                    )

            model_calls += 1
            call_num = self.trace.next_call_number()
            self.trace.emit("model_start", task_id="parent", call_number=call_num, turn=model_calls)
            req_start = perf_counter()
            try:
                assistant: AssistantMessage = self.backend.complete(
                    self.messages,
                    active_tools,
                    current_system,
                )
            except Exception as error:
                self.trace.emit(
                    "model_end",
                    task_id="parent",
                    call_number=call_num,
                    total_tokens=None,
                    error=f"{type(error).__name__}: {error}",
                )
                self._record_metric(
                    {
                        "event": "model_request",
                        "turn": model_calls,
                        "prompt_tokens_est": token_count,
                        "elapsed_ms": round((perf_counter() - req_start) * 1000, 2),
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
                return (
                    RunResult(
                        status="error",
                        model_calls=model_calls,
                        tool_calls=tool_calls_count,
                        error=f"{type(error).__name__}: {error}",
                    ),
                    recorded_checks,
                )

            completion_tokens_est = count_tokens([assistant], [], "")
            self.trace.emit(
                "model_end",
                task_id="parent",
                call_number=call_num,
                total_tokens=token_count + completion_tokens_est,
                tool_call_count=len(assistant.tool_calls),
            )
            self._record_metric(
                {
                    "event": "model_request",
                    "turn": model_calls,
                    "prompt_tokens_est": token_count,
                    "completion_tokens_est": completion_tokens_est,
                    "elapsed_ms": round((perf_counter() - req_start) * 1000, 2),
                    "tool_call_count": len(assistant.tool_calls),
                }
            )

            self._append_message(assistant)
            self._safe_display_assistant(assistant)
            last_assistant_content = assistant.content

            if not assistant.tool_calls:
                checks_summary = [
                    {"name": str(c.get("command", "bash"))[:40], "passed": c.get("exit_code") == 0}
                    for c in recorded_checks
                ]
                self.trace.emit(
                    "decision",
                    task_id="parent",
                    accepted=all(c["passed"] for c in checks_summary) if checks_summary else True,
                    checks=checks_summary,
                )
                return (
                    RunResult(
                        answer=assistant.content,
                        status="complete",
                        model_calls=model_calls,
                        tool_calls=tool_calls_count,
                    ),
                    recorded_checks,
                )

            for call in assistant.tool_calls:
                tool_calls_count += 1
                arguments_json = json.dumps(call.arguments, sort_keys=True, ensure_ascii=False)
                sig = (call.name, arguments_json)
                if sig == last_call_sig:
                    consecutive_repeated += 1
                else:
                    last_call_sig = sig
                    consecutive_repeated = 1

                repeat_limit = 12 if call.name == "get_subagent_result" else self.max_repeated_calls
                if consecutive_repeated >= repeat_limit:
                    return (
                        RunResult(
                            answer=last_assistant_content,
                            status="repeated_call",
                            model_calls=model_calls,
                            tool_calls=tool_calls_count,
                            error=f"Repeated tool call detected: {call.name}",
                        ),
                        recorded_checks,
                    )

                self._safe_display_tool_call(call)
                self.trace.emit("tool_call", task_id="parent", name=call.name, arguments=call.arguments)
                tool_start = perf_counter()
                result_data, is_error = self._dispatch_tool(call)
                tool_elapsed_ms = round((perf_counter() - tool_start) * 1000, 2)
                self.trace.emit(
                    "tool_result",
                    task_id="parent",
                    name=call.name,
                    is_error=is_error,
                    output=json.dumps(result_data, ensure_ascii=False)[:300],
                )

                self._record_metric(
                    {
                        "event": "tool_call",
                        "turn": model_calls,
                        "tool_call_id": call.id,
                        "tool": call.name,
                        "elapsed_ms": tool_elapsed_ms,
                        "is_error": is_error,
                    }
                )
                if call.name == "bash":
                    recorded_checks.append(
                        {
                            "command": call.arguments.get("command", ""),
                            "exit_code": result_data.get("exit_code"),
                            "timed_out": result_data.get("timed_out", False),
                            "stdout": result_data.get("stdout", ""),
                            "stderr": result_data.get("stderr", ""),
                        }
                    )

                tool_msg = ToolMessage(
                    tool_call_id=call.id,
                    name=call.name,
                    content=json.dumps(result_data, ensure_ascii=False),
                    is_error=is_error,
                )
                self._append_message(tool_msg)
                self._safe_display_tool_result(tool_msg)

        return (
            RunResult(
                answer=last_assistant_content,
                status="max_turns",
                model_calls=model_calls,
                tool_calls=tool_calls_count,
                error=f"Exceeded maximum turns limit of {self.max_turns}",
            ),
            recorded_checks,
        )

    def compact(self) -> str:
        """Compact conversation history and update working memory."""
        system_prompt = self._get_system_prompt()
        old_count = count_tokens(self.messages, self._get_active_tools(), system_prompt)
        new_messages, summary = compact_history(self.backend, self.messages, system_prompt)
        self.messages = new_messages
        new_count = count_tokens(self.messages, self._get_active_tools(), system_prompt)
        if self.session_path:
            append_checkpoint_to_session(self.session_path, summary, self.messages)
        return f"Compacted history: input reduced from {old_count} to {new_count} tokens."

    def clear(self) -> None:
        """Clear conversation history."""
        self.messages = []

    def close(self) -> None:
        """Close active background subagents, MCP connections, and isolated worktrees."""
        if self.subagents is not None:
            self.subagents.close()
        if self.mcp is not None:
            self.mcp.close()
        if self.worktree_manager is not None:
            self.worktree_manager.cleanup_all()
