"""Summarize tool use and independent checks for one budget task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pilab.core.tools import ARGUMENT_MODELS


def evaluate_run(transcript: list[dict], check: dict) -> dict:
    """Count calls, validate their arguments, and summarize the outcome.

    Return tool_calls, valid_call_rate (None if there are no calls),
    execution_errors, output_correct, variants_correct, data_unchanged,
    and task_success. Reuse your tool argument models. Count execution
    errors only for schema-valid calls whose result has is_error=True.
    Task success requires all three independent checks to pass.
    """
    total_calls = 0
    valid_calls = 0
    execution_errors = 0

    tool_results: dict[str, dict] = {}
    for message in transcript:
        if message.get("role") == "tool":
            call_id = message.get("tool_call_id")
            if call_id:
                tool_results[call_id] = message

    for message in transcript:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                total_calls += 1
                call_id = call.get("id")
                name = call.get("name")
                arguments = call.get("arguments", {})
                if name is None and "function" in call:
                    name = call["function"].get("name")
                    arguments = call["function"].get("arguments", {})

                is_valid = False
                if name in ARGUMENT_MODELS:
                    model_cls = ARGUMENT_MODELS[name]
                    try:
                        if isinstance(arguments, str):
                            model_cls.model_validate_json(arguments)
                        elif isinstance(arguments, dict):
                            model_cls.model_validate(arguments)
                        else:
                            raise ValueError(f"Invalid arguments type: {type(arguments)}")
                        is_valid = True
                    except Exception:
                        is_valid = False

                if is_valid:
                    valid_calls += 1
                    result_msg = tool_results.get(call_id)
                    if result_msg and result_msg.get("is_error") is True:
                        execution_errors += 1

    valid_call_rate = (valid_calls / total_calls) if total_calls > 0 else None
    output_correct = bool(check.get("output_correct", False))
    variants_correct = bool(check.get("variants_correct", False))
    data_unchanged = bool(check.get("data_unchanged", False))
    task_success = output_correct and variants_correct and data_unchanged

    return {
        "tool_calls": total_calls,
        "valid_call_rate": valid_call_rate,
        "execution_errors": execution_errors,
        "output_correct": output_correct,
        "variants_correct": variants_correct,
        "data_unchanged": data_unchanged,
        "task_success": task_success,
    }


def _read_file_text(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    return raw.decode("utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate one recorded budget task")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--check", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in _read_file_text(args.run).splitlines() if line.strip()]
    if len(rows) != 1:
        parser.error("--run must contain exactly one JSONL result")
    check = json.loads(_read_file_text(args.check))
    report = evaluate_run(rows[0]["transcript"], check)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
