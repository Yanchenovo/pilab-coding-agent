"""Subagent orchestration, parent-child communication, steering, cancellation, and resume."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from threading import Condition, Lock, Thread
from typing import Any

from pilab_support.llm import ModelBackend
from pilab_support.messages import AssistantMessage, Message, ToolCall, ToolMessage, UserMessage
from pydantic import BaseModel, ConfigDict, Field

SUBAGENT_TOOL_NAMES = {
    "spawn_subagent",
    "get_subagent_result",
    "steer_subagent",
    "cancel_subagent",
    "resume",
    "send_message",
}

TERMINAL_STATUSES = {"completed", "no_evidence", "failed", "timed_out", "cancelled"}
DEFAULT_CHILD_MAX_TURNS = 6
DEFAULT_CHILD_DEADLINE = 90.0


class SpawnSubagentArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    task: str = Field(min_length=1, description="Complete child brief: goal, context, limits, and output.")
    tools: list[str] | None = Field(
        default=None,
        description="Exact tool names the child may use. If omitted, the child gets no optional tools.",
    )
    isolate: bool = Field(
        default=False,
        description="When true and git worktree support is enabled, run in an isolated git worktree.",
    )


class GetSubagentResultArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    agent_id: str = Field(min_length=1, description="Child agent_id returned by spawn_subagent or resume.")
    wait: bool = Field(
        default=False,
        description="If true, wait until the child finishes or asks the parent a question.",
    )


class SteerSubagentArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    agent_id: str = Field(min_length=1, description="Running child agent_id.")
    message: str = Field(min_length=1, description="New steering instruction for the next model turn.")


class CancelSubagentArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    agent_id: str = Field(min_length=1, description="Active child agent_id to cancel.")


class ResumeSubagentArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    agent_id: str = Field(min_length=1, description="Finished child agent_id to resume.")
    prompt: str = Field(min_length=1, description="Follow-up instruction continuing earlier observations.")


class SendMessageArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    agent_id: str = Field(min_length=1, description="Child agent_id waiting for a parent reply.")
    message: str = Field(min_length=1, description="Reply delivered to the waiting child.")


class AskParentArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: str = Field(min_length=1, description="Specific clarification question for the parent agent.")


SUBAGENT_ARGUMENT_MODELS: dict[str, type[BaseModel]] = {
    "spawn_subagent": SpawnSubagentArguments,
    "get_subagent_result": GetSubagentResultArguments,
    "steer_subagent": SteerSubagentArguments,
    "cancel_subagent": CancelSubagentArguments,
    "resume": ResumeSubagentArguments,
    "send_message": SendMessageArguments,
}


def build_subagent_tools() -> list[dict[str, object]]:
    """Return parent-facing subagent delegation and control tool definitions."""
    return [
        {
            "type": "function",
            "function": {
                "name": "spawn_subagent",
                "description": (
                    "Start a background subagent with a self-contained task brief and exact allowed "
                    "tool names. Immediately returns the child agent_id."
                ),
                "parameters": SpawnSubagentArguments.model_json_schema(),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_subagent_result",
                "description": (
                    "Check status or wait for one subagent. With wait=true, returns as soon as the child "
                    "reaches a terminal state or calls ask_parent (status='waiting_for_parent')."
                ),
                "parameters": GetSubagentResultArguments.model_json_schema(),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "steer_subagent",
                "description": (
                    "Send a new steering instruction to a running subagent before its next model turn."
                ),
                "parameters": SteerSubagentArguments.model_json_schema(),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "cancel_subagent",
                "description": "Cancel an active subagent and record cancellation when it stops.",
                "parameters": CancelSubagentArguments.model_json_schema(),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "resume",
                "description": (
                    "Continue a finished subagent's conversation (preserving earlier observations) with a "
                    "follow-up prompt. Starts a background run and returns its agent_id."
                ),
                "parameters": ResumeSubagentArguments.model_json_schema(),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "send_message",
                "description": "Deliver the parent's reply to a subagent in status='waiting_for_parent'.",
                "parameters": SendMessageArguments.model_json_schema(),
            },
        },
    ]


def ask_parent_tool() -> dict[str, object]:
    """Return the child-facing ask_parent tool definition."""
    return {
        "type": "function",
        "function": {
            "name": "ask_parent",
            "description": (
                "Pause and ask the parent agent a clarifying question when blocked by missing "
                "requirements or ambiguity. Do not call this unless necessary."
            ),
            "parameters": AskParentArguments.model_json_schema(),
        },
    }


@dataclass
class SubagentRecord:
    agent_id: str
    task: str
    allowed_tool_names: set[str]
    mode: str
    tool_definitions: list[dict[str, object]]
    system_prompt: str
    max_turns: int = DEFAULT_CHILD_MAX_TURNS
    deadline_seconds: float = DEFAULT_CHILD_DEADLINE
    worktree_id: str | None = None
    worktree_path: Path | None = None

    messages: list[Message] = field(default_factory=list)
    status: str = "running"
    summary: str = ""
    error: str | None = None
    pending_question: str | None = None
    parent_reply: str | None = None
    steering_queue: list[str] = field(default_factory=list)
    cancel_requested: bool = False
    deadline: float = 0.0
    thread: Thread | None = None
    lock: Lock = field(default_factory=Lock)
    cond: Condition = field(init=False)

    def __post_init__(self) -> None:
        self.cond = Condition(self.lock)

    def snapshot(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "agent_id": self.agent_id,
            "status": self.status,
            "summary": self.summary,
            "error": self.error,
        }
        if self.status == "waiting_for_parent" and self.pending_question is not None:
            payload["question"] = self.pending_question
        if self.worktree_id is not None:
            payload["worktree_id"] = self.worktree_id
        if self.worktree_path is not None:
            payload["worktree_path"] = str(self.worktree_path)
        return payload


class SubagentManager:
    """Manage session-local background subagents, permissions, and parent-child synchronization."""

    def __init__(
        self,
        *,
        backend: ModelBackend,
        workspace: Path,
        get_parent_mode: Callable[[], str],
        get_permitted_tools: Callable[[], dict[str, dict[str, object]]],
        execute_non_subagent_tool: Callable[[ToolCall, str, set[str]], tuple[dict[str, object], bool]],
        child_max_turns: int = DEFAULT_CHILD_MAX_TURNS,
        child_deadline: float = DEFAULT_CHILD_DEADLINE,
        trace: Any = None,
        worktree_manager: Any = None,
        default_isolate: bool = False,
    ) -> None:
        self.backend = backend
        self.workspace = workspace
        self.get_parent_mode = get_parent_mode
        self.get_permitted_tools = get_permitted_tools
        self.execute_non_subagent_tool = execute_non_subagent_tool
        self.child_max_turns = child_max_turns
        self.child_deadline = child_deadline
        self.trace = trace
        self.worktree_manager = worktree_manager
        self.default_isolate = default_isolate

        self._lock = Lock()
        self._counter = 0
        self._children: dict[str, SubagentRecord] = {}
        self._closed = False

    def _validate_args(self, name: str, arguments: dict[str, object] | str) -> dict[str, Any]:
        model = SUBAGENT_ARGUMENT_MODELS.get(name)
        if model is None:
            raise ValueError(f"Unknown subagent tool: {name}")
        if isinstance(arguments, str):
            validated = model.model_validate_json(arguments)
        elif isinstance(arguments, dict):
            validated = model.model_validate(arguments)
        else:
            raise ValueError(f"Invalid arguments type: {type(arguments).__name__}")
        return validated.model_dump()

    def dispatch(self, call: ToolCall) -> tuple[dict[str, object], bool]:
        """Validate and execute one parent-facing subagent management tool call."""
        try:
            args = self._validate_args(call.name, call.arguments)
        except Exception as exc:
            return {"error": f"Validation error for tool '{call.name}': {exc}"}, True

        if call.name == "spawn_subagent":
            return self.spawn_subagent(
                task=args["task"],
                tools=args.get("tools"),
                isolate=bool(args.get("isolate", False)),
            )
        if call.name == "get_subagent_result":
            return self.get_subagent_result(agent_id=args["agent_id"], wait=args.get("wait", False))
        if call.name == "steer_subagent":
            return self.steer_subagent(agent_id=args["agent_id"], message=args["message"])
        if call.name == "cancel_subagent":
            return self.cancel_subagent(agent_id=args["agent_id"])
        if call.name == "resume":
            return self.resume(agent_id=args["agent_id"], prompt=args["prompt"])
        if call.name == "send_message":
            return self.send_message(agent_id=args["agent_id"], message=args["message"])
        return {"error": f"Unknown subagent tool: {call.name}"}, True

    def spawn_subagent(
        self,
        task: str,
        tools: list[str] | None = None,
        isolate: bool = False,
    ) -> tuple[dict[str, object], bool]:
        with self._lock:
            if self._closed:
                return {"error": "Agent is closing; cannot spawn new subagents."}, True

        parent_mode = self.get_parent_mode()
        permitted_map = self.get_permitted_tools()
        requested = list(tools) if tools is not None else []

        selected_names: set[str] = set()
        selected_defs: list[dict[str, object]] = [ask_parent_tool()]
        disallowed: list[str] = []

        for tool_name in requested:
            if tool_name == "ask_parent":
                continue
            if tool_name in SUBAGENT_TOOL_NAMES:
                disallowed.append(tool_name)
                continue
            if tool_name not in permitted_map:
                disallowed.append(tool_name)
                continue
            if tool_name not in selected_names:
                selected_names.add(tool_name)
                selected_defs.append(permitted_map[tool_name])

        if disallowed:
            return {
                "error": (
                    f"Tool(s) {disallowed} are not available or not permitted in mode '{parent_mode}'. "
                    f"Permitted tools: {sorted(permitted_map)}."
                )
            }, True

        with self._lock:
            self._counter += 1
            agent_id = f"subagent-{self._counter}"

        wt_id: str | None = None
        wt_path: Path | None = None
        if (isolate or self.default_isolate) and self.worktree_manager is not None:
            handle = self.worktree_manager.create(agent_id)
            if handle.isolated:
                wt_id = handle.worktree_id
                wt_path = handle.path

        effective_ws = wt_path if wt_path is not None else self.workspace
        system_prompt = (
            f"You are focused subagent '{agent_id}' working in workspace {effective_ws}.\n"
            f"Allowed tools: {sorted(selected_names)} plus ask_parent.\n"
            "Use only your assigned tools and cite concrete observed facts, file paths, or values.\n"
            "Do not invent file contents or command output.\n"
            "Only call ask_parent if you are genuinely blocked by missing requirements or ambiguity.\n"
            "If you cannot find the requested evidence with your tools, begin your final answer with "
            "'NO_EVIDENCE:' and explain what you checked and what was missing."
        )

        record = SubagentRecord(
            agent_id=agent_id,
            task=task,
            allowed_tool_names=selected_names,
            mode=parent_mode,
            tool_definitions=selected_defs,
            system_prompt=system_prompt,
            max_turns=self.child_max_turns,
            deadline_seconds=self.child_deadline,
            worktree_id=wt_id,
            worktree_path=wt_path,
            messages=[UserMessage(content=task)],
        )

        with self._lock:
            self._children[agent_id] = record

        if self.trace is not None:
            self.trace.emit("worker_start", task_id=agent_id, tools=sorted(selected_names), worktree=wt_id)

        self._launch_worker(record)
        payload: dict[str, object] = {"agent_id": agent_id, "status": "running"}
        if wt_id is not None and wt_path is not None:
            payload["worktree_id"] = wt_id
            payload["worktree_path"] = str(wt_path)
        return payload, False

    def _launch_worker(self, record: SubagentRecord) -> None:
        with record.lock:
            record.status = "running"
            record.summary = ""
            record.error = None
            record.cancel_requested = False
            record.pending_question = None
            record.parent_reply = None
            record.deadline = time.monotonic() + record.deadline_seconds

        thread = Thread(
            target=self._run_child_loop,
            args=(record,),
            name=f"pilab-{record.agent_id}",
            daemon=True,
        )
        record.thread = thread
        thread.start()

    def _emit_worker_end(self, record: SubagentRecord) -> None:
        if self.trace is not None:
            self.trace.emit("worker_end", task_id=record.agent_id, status=record.status, error=record.error)

    def _run_child_loop(self, record: SubagentRecord) -> None:
        turns = 0
        last_content = ""

        try:
            while turns < record.max_turns:
                with record.lock:
                    if record.cancel_requested:
                        record.status = "cancelled"
                        record.summary = last_content
                        record.error = "Cancelled by parent."
                        self._emit_worker_end(record)
                        record.cond.notify_all()
                        return
                    if time.monotonic() >= record.deadline:
                        record.status = "timed_out"
                        record.summary = last_content
                        record.error = f"Subagent exceeded {record.deadline_seconds:.0f}s deadline."
                        self._emit_worker_end(record)
                        record.cond.notify_all()
                        return
                    if record.steering_queue:
                        for note in record.steering_queue:
                            record.messages.append(
                                UserMessage(content=f"[Steering instruction from parent]: {note}")
                            )
                        record.steering_queue.clear()
                    msgs_snapshot = list(record.messages)

                turns += 1
                call_num = self.trace.next_call_number() if self.trace is not None else turns
                if self.trace is not None:
                    self.trace.emit("model_start", task_id=record.agent_id, call_number=call_num)
                assistant = self.backend.complete(
                    msgs_snapshot,
                    record.tool_definitions,
                    record.system_prompt,
                )
                if self.trace is not None:
                    self.trace.emit(
                        "model_end",
                        task_id=record.agent_id,
                        call_number=call_num,
                        total_tokens=None,
                    )

                with record.lock:
                    record.messages.append(assistant)
                    last_content = assistant.content or last_content
                    if record.cancel_requested:
                        self._repair_unanswered_calls(record)
                        record.status = "cancelled"
                        record.summary = last_content
                        record.error = "Cancelled by parent."
                        self._emit_worker_end(record)
                        record.cond.notify_all()
                        return
                    if time.monotonic() >= record.deadline:
                        self._repair_unanswered_calls(record)
                        record.status = "timed_out"
                        record.summary = last_content
                        record.error = f"Subagent exceeded {record.deadline_seconds:.0f}s deadline."
                        self._emit_worker_end(record)
                        record.cond.notify_all()
                        return

                if not assistant.tool_calls:
                    text = (assistant.content or "").strip()
                    with record.lock:
                        if text.upper().startswith("NO_EVIDENCE:"):
                            record.status = "no_evidence"
                            record.summary = text
                        else:
                            record.status = "completed"
                            record.summary = text
                        record.error = None
                        self._emit_worker_end(record)
                        record.cond.notify_all()
                    return

                for call in assistant.tool_calls:
                    with record.lock:
                        if record.cancel_requested:
                            self._repair_unanswered_calls(record)
                            record.status = "cancelled"
                            record.summary = last_content
                            record.error = "Cancelled by parent."
                            self._emit_worker_end(record)
                            record.cond.notify_all()
                            return
                        if time.monotonic() >= record.deadline:
                            self._repair_unanswered_calls(record)
                            record.status = "timed_out"
                            record.summary = last_content
                            record.error = f"Subagent exceeded {record.deadline_seconds:.0f}s deadline."
                            self._emit_worker_end(record)
                            record.cond.notify_all()
                            return

                    if self.trace is not None:
                        self.trace.emit(
                            "tool_call",
                            task_id=record.agent_id,
                            name=call.name,
                            arguments=call.arguments,
                        )
                    if call.name == "ask_parent":
                        result_data, is_error = self._handle_ask_parent(record, call)
                    elif call.name in record.allowed_tool_names:
                        result_data, is_error = self.execute_non_subagent_tool(
                            call,
                            record.mode,
                            record.allowed_tool_names,
                        )
                    else:
                        result_data = {
                            "error": f"Tool '{call.name}' is not permitted for subagent '{record.agent_id}'."
                        }
                        is_error = True
                    if self.trace is not None:
                        self.trace.emit(
                            "tool_result",
                            task_id=record.agent_id,
                            name=call.name,
                            is_error=is_error,
                            output=json.dumps(result_data, ensure_ascii=False)[:300],
                        )

                    tool_msg = ToolMessage(
                        tool_call_id=call.id,
                        name=call.name,
                        content=json.dumps(result_data, ensure_ascii=False),
                        is_error=is_error,
                    )
                    with record.lock:
                        record.messages.append(tool_msg)

            with record.lock:
                self._repair_unanswered_calls(record)
                record.status = "failed"
                record.summary = last_content
                record.error = f"Exceeded subagent turn limit of {record.max_turns}."
                self._emit_worker_end(record)
                record.cond.notify_all()

        except Exception as exc:
            with record.lock:
                self._repair_unanswered_calls(record)
                record.status = "failed"
                record.summary = last_content
                record.error = f"{type(exc).__name__}: {exc}"
                self._emit_worker_end(record)
                record.cond.notify_all()

    @staticmethod
    def _repair_unanswered_calls(record: SubagentRecord) -> None:
        """Ensure every AssistantMessage tool_call in record.messages has a matching ToolMessage."""
        answered_ids = {m.tool_call_id for m in record.messages if isinstance(m, ToolMessage)}
        missing: list[ToolCall] = []
        for m in record.messages:
            if isinstance(m, AssistantMessage):
                for call in m.tool_calls:
                    if call.id not in answered_ids:
                        missing.append(call)
        for call in missing:
            record.messages.append(
                ToolMessage(
                    tool_call_id=call.id,
                    name=call.name,
                    content=json.dumps({"error": "Tool call interrupted before completion."}),
                    is_error=True,
                )
            )

    def _handle_ask_parent(
        self,
        record: SubagentRecord,
        call: ToolCall,
    ) -> tuple[dict[str, object], bool]:
        raw_args = call.arguments
        if isinstance(raw_args, str):
            try:
                parsed = AskParentArguments.model_validate_json(raw_args)
            except Exception as exc:
                return {"error": f"Validation error for ask_parent: {exc}"}, True
        elif isinstance(raw_args, dict):
            try:
                parsed = AskParentArguments.model_validate(raw_args)
            except Exception as exc:
                return {"error": f"Validation error for ask_parent: {exc}"}, True
        else:
            return {"error": "Invalid arguments for ask_parent."}, True

        with record.lock:
            record.status = "waiting_for_parent"
            record.pending_question = parsed.question
            record.parent_reply = None
            record.cond.notify_all()

            while (
                record.parent_reply is None
                and not record.cancel_requested
                and time.monotonic() < record.deadline
            ):
                remaining = record.deadline - time.monotonic()
                if remaining <= 0:
                    break
                record.cond.wait(timeout=min(0.5, remaining))

            if record.cancel_requested:
                record.pending_question = None
                return {"error": "Subagent cancelled while waiting for parent reply."}, True
            if record.parent_reply is None:
                record.pending_question = None
                return {"error": "Timed out waiting for parent reply."}, True

            reply = record.parent_reply
            record.pending_question = None
            record.parent_reply = None
            record.status = "running"
            return {"parent_reply": reply}, False

    def _get_record(self, agent_id: str) -> SubagentRecord | None:
        with self._lock:
            return self._children.get(agent_id)

    def get_subagent_result(self, agent_id: str, wait: bool = False) -> tuple[dict[str, object], bool]:
        record = self._get_record(agent_id)
        if record is None:
            return {"error": f"Unknown agent_id: {agent_id}"}, True

        with record.lock:
            if wait:
                while record.status == "running":
                    remaining = record.deadline - time.monotonic()
                    if remaining <= 0:
                        record.status = "timed_out"
                        record.error = f"Subagent exceeded {record.deadline_seconds:.0f}s deadline."
                        break
                    record.cond.wait(timeout=min(0.5, remaining))
            return record.snapshot(), False

    def steer_subagent(self, agent_id: str, message: str) -> tuple[dict[str, object], bool]:
        record = self._get_record(agent_id)
        if record is None:
            return {"error": f"Unknown agent_id: {agent_id}"}, True

        with record.lock:
            if record.status != "running":
                hint = (
                    " Use send_message to reply to its question."
                    if record.status == "waiting_for_parent"
                    else ""
                )
                return {
                    "error": f"Cannot steer subagent '{agent_id}': state is '{record.status}'.{hint}"
                }, True
            record.steering_queue.append(message)
            return {
                "agent_id": agent_id,
                "status": record.status,
                "acknowledged": True,
            }, False

    def cancel_subagent(self, agent_id: str) -> tuple[dict[str, object], bool]:
        record = self._get_record(agent_id)
        if record is None:
            return {"error": f"Unknown agent_id: {agent_id}"}, True

        with record.lock:
            if record.status in TERMINAL_STATUSES:
                return {
                    "error": (
                        f"Cannot cancel subagent '{agent_id}': already in terminal state '{record.status}'."
                    )
                }, True
            record.cancel_requested = True
            record.cond.notify_all()
            return {
                "agent_id": agent_id,
                "status": "cancelling",
                "acknowledged": True,
            }, False

    def send_message(self, agent_id: str, message: str) -> tuple[dict[str, object], bool]:
        record = self._get_record(agent_id)
        if record is None:
            return {"error": f"Unknown agent_id: {agent_id}"}, True

        with record.lock:
            if record.status != "waiting_for_parent":
                return {
                    "error": (
                        f"Cannot send_message to subagent '{agent_id}': state is '{record.status}', "
                        "expected 'waiting_for_parent'."
                    )
                }, True
            record.parent_reply = message
            record.status = "running"
            record.cond.notify_all()
            return {
                "agent_id": agent_id,
                "delivered": True,
                "status": "running",
            }, False

    def resume(self, agent_id: str, prompt: str) -> tuple[dict[str, object], bool]:
        with self._lock:
            if self._closed:
                return {"error": "Agent is closing; cannot resume subagents."}, True
            record = self._children.get(agent_id)

        if record is None:
            return {"error": f"Unknown agent_id: {agent_id}"}, True

        with record.lock:
            if record.status not in TERMINAL_STATUSES:
                return {
                    "error": f"Cannot resume subagent '{agent_id}': currently active ('{record.status}')."
                }, True
            self._repair_unanswered_calls(record)
            record.messages.append(UserMessage(content=prompt))

        self._launch_worker(record)
        return {"agent_id": agent_id, "status": "running"}, False

    def close(self) -> None:
        """Cancel all active subagents and wait for background threads to terminate."""
        with self._lock:
            self._closed = True
            records = list(self._children.values())

        for record in records:
            with record.lock:
                if record.status not in TERMINAL_STATUSES:
                    record.cancel_requested = True
                    record.cond.notify_all()

        for record in records:
            if record.thread is not None and record.thread.is_alive():
                record.thread.join(timeout=5.0)
