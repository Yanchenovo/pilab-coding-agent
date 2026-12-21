"""Session persistence, recovery, and message pairing verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pilab_support.messages import (
    MESSAGE_ADAPTER,
    AssistantMessage,
    Message,
    StrictModel,
    ToolCall,
    ToolMessage,
    UserMessage,
)


class SessionHeader(StrictModel):
    type: Literal["session"] = "session"
    version: Literal[1] = 1
    cwd: str


class MessageEntry(StrictModel):
    type: Literal["message"] = "message"
    message: dict[str, Any]


class CheckpointEntry(StrictModel):
    type: Literal["checkpoint"] = "checkpoint"
    summary: str
    messages: list[dict[str, Any]]


def _parse_message_dict(raw: dict[str, Any]) -> Message:
    return MESSAGE_ADAPTER.validate_python(raw)


def init_session(session_path: Path, workspace: Path) -> list[Message]:
    """Initialize or restore a conversation session from a JSONL file."""
    workspace_resolved = workspace.resolve()
    target = session_path.resolve()

    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        header = SessionHeader(type="session", version=1, cwd=str(workspace_resolved))
        target.write_text(header.model_dump_json() + "\n", encoding="utf-8")
        return []

    lines = [line.strip() for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        header = SessionHeader(type="session", version=1, cwd=str(workspace_resolved))
        target.write_text(header.model_dump_json() + "\n", encoding="utf-8")
        return []

    try:
        header = SessionHeader.model_validate_json(lines[0])
    except Exception as exc:
        raise ValueError(f"Invalid session file header: {exc}") from exc

    if Path(header.cwd).resolve() != workspace_resolved:
        raise ValueError(
            f"Session workspace mismatch: session is for '{header.cwd}', "
            f"but current workspace is '{workspace_resolved}'"
        )

    restored_messages: list[Message] = []
    for line in lines[1:]:
        data = json.loads(line)
        entry_type = data.get("type")
        if entry_type == "checkpoint":
            checkpoint = CheckpointEntry.model_validate(data)
            restored_messages = [UserMessage(content=f"[Working Memory Summary]\n{checkpoint.summary}")]
            restored_messages.extend(_parse_message_dict(m) for m in checkpoint.messages)
        elif entry_type == "message":
            entry = MessageEntry.model_validate(data)
            restored_messages.append(_parse_message_dict(entry.message))

    # Verify tool call and tool result pairing
    recorded_calls: dict[str, ToolCall] = {}
    completed_call_ids: set[str] = set()

    for msg in restored_messages:
        if isinstance(msg, AssistantMessage):
            for call in msg.tool_calls:
                recorded_calls[call.id] = call
        elif isinstance(msg, ToolMessage):
            completed_call_ids.add(msg.tool_call_id)

    missing_results = [cid for cid in recorded_calls if cid not in completed_call_ids]
    if missing_results:
        raise ValueError(f"Incomplete session: tool call '{missing_results[0]}' has no matching tool result.")

    return restored_messages


def append_message_to_session(session_path: Path, message: Message) -> None:
    """Append one message record to the session JSONL file."""
    entry = MessageEntry(
        type="message",
        message=message.model_dump(mode="json", exclude={"timestamp"}),
    )
    with session_path.open("a", encoding="utf-8") as f:
        f.write(entry.model_dump_json() + "\n")


def append_checkpoint_to_session(
    session_path: Path,
    summary: str,
    retained_messages: list[Message],
) -> None:
    """Write a compaction checkpoint record to the session JSONL file."""
    entry = CheckpointEntry(
        type="checkpoint",
        summary=summary,
        messages=[m.model_dump(mode="json", exclude={"timestamp"}) for m in retained_messages],
    )
    with session_path.open("a", encoding="utf-8") as f:
        f.write(entry.model_dump_json() + "\n")
