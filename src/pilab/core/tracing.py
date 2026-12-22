"""Structured JSONL tracing and Lab 11 failure-attribution analysis."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from time import monotonic


class TraceRecorder:
    """Thread-safe JSONL event recorder compatible with the Lab 11 trace viewer."""

    def __init__(self, path: Path | None = None, *, run_id: str = "main") -> None:
        self.path = path
        self.run_id = run_id
        self._start = monotonic()
        self._lock = Lock()
        self._call_counter = 0
        self.events: list[dict[str, object]] = []

    def next_call_number(self) -> int:
        with self._lock:
            self._call_counter += 1
            return self._call_counter

    def emit(self, event: str, *, task_id: str = "parent", **fields: object) -> dict[str, object]:
        record: dict[str, object] = {
            "time_s": round(monotonic() - self._start, 4),
            "event": event,
            "task_id": task_id,
            **fields,
        }
        with self._lock:
            self.events.append(record)
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


def load_trace(path: Path) -> list[dict[str, object]]:
    """Read JSONL trace events from disk, ignoring blank lines."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def summarize_trace(events: list[dict[str, object]]) -> dict[str, object]:
    """Summarize model calls, token usage, workers, acceptance, and first stop.

    Attribution priority:
    1. worker_end with status != "completed" -> "execution"
    2. merge_blocked or stale_result_rejected without subsequent merge_completed -> "decomposition"
    3. failed checks in final decision -> "verification"
    """
    if not events:
        return {
            "model_calls": 0,
            "total_tokens": 0,
            "workers": {},
            "elapsed_s": 0.0,
            "accepted": None,
            "first_stop": None,
            "attribution": None,
        }

    starts: dict[object, bool] = {}
    ends: dict[object, int | None] = {}
    workers: dict[str, str] = {}
    decision: dict[str, object] | None = None
    merge_completed = False
    merge_blocked = False
    stale_rejected = False
    elapsed_s = 0.0

    for event in events:
        time_val = event.get("time_s", 0)
        if isinstance(time_val, (int, float)) and time_val > elapsed_s:
            elapsed_s = float(time_val)

        kind = event.get("event")
        if kind == "model_start":
            starts[event.get("call_number")] = True
        elif kind == "model_end":
            raw_tokens = event.get("total_tokens")
            ends[event.get("call_number")] = int(raw_tokens) if isinstance(raw_tokens, int) else None
        elif kind == "worker_end":
            task_id = str(event.get("task_id", "unknown"))
            workers[task_id] = str(event.get("status", "unknown"))
        elif kind == "decision":
            decision = event
        elif kind == "merge_completed":
            merge_completed = True
        elif kind == "merge_blocked":
            merge_blocked = True
        elif kind == "stale_result_rejected":
            stale_rejected = True

    model_calls = len(starts)
    total_tokens: int | None = None
    if starts and all(call in ends and ends[call] is not None for call in starts):
        total_tokens = sum(ends[call] or 0 for call in starts)
    elif not starts:
        total_tokens = 0

    accepted = decision.get("accepted") if decision is not None else None
    first_stop: str | None = None
    attribution: str | None = None

    if accepted is not True:
        failed_worker = next(
            (e for e in events if e.get("event") == "worker_end" and e.get("status") != "completed"),
            None,
        )
        if failed_worker is not None:
            first_stop = f"worker:{failed_worker.get('task_id')}:{failed_worker.get('status')}"
            attribution = "execution"
        elif merge_blocked or (stale_rejected and not merge_completed):
            first_stop = "merge"
            attribution = "decomposition"
        elif decision is not None and isinstance(decision.get("checks"), list):
            failed_checks = [
                str(c.get("name", "unnamed"))
                for c in decision["checks"]
                if isinstance(c, dict) and not c.get("passed")
            ]
            if failed_checks:
                first_stop = f"checks:{','.join(failed_checks)}"
                attribution = "verification"

    return {
        "model_calls": model_calls,
        "total_tokens": total_tokens,
        "workers": workers,
        "elapsed_s": round(elapsed_s, 4),
        "accepted": accepted,
        "first_stop": first_stop,
        "attribution": attribution,
    }


def trace_viewer_html_path() -> Path | None:
    """Locate the bundled offline trace viewer HTML file if present."""
    candidate = Path(__file__).resolve().parents[3] / "tools" / "trace-viewer" / "index.html"
    return candidate if candidate.is_file() else None


def export_trace_html(trace_path: Path, output_path: Path) -> Path:
    """Embed a JSONL trace into a standalone offline HTML viewer file."""
    events = load_trace(trace_path)
    template_path = trace_viewer_html_path()
    if template_path is None:
        raise FileNotFoundError("Trace viewer template tools/trace-viewer/index.html not found.")
    template = template_path.read_text(encoding="utf-8")
    embedded = json.dumps(events, ensure_ascii=False).replace("</", "<\\/")
    bootstrap = (
        f"<script>window.__EMBEDDED_TRACE__ = {embedded};"
        f"window.__EMBEDDED_TRACE_NAME__ = {json.dumps(trace_path.name)};</script>"
    )
    html = template.replace("</body>", f"{bootstrap}\n</body>", 1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path
