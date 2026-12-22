"""Connect the PiLab Agent Harness to the command-line runner and utility subcommands."""

import argparse
import json
import os
import sys
from pathlib import Path

from pilab_support.cli import add_batch_command, create_parser, run_cli

from pilab import __version__
from pilab.app import AppConfig, create_agent
from pilab.core.safety import scan_path
from pilab.core.tracing import export_trace_html, load_trace, summarize_trace


def build_parser() -> argparse.ArgumentParser:
    parser = create_parser(description="PiLab Coding Agent Harness", version=__version__)
    parser.add_argument("--session", type=Path)
    parser.add_argument("--skill", action="append", default=[])
    parser.add_argument("--context-limit", type=int, default=32000)
    parser.add_argument("--output-reserve", type=int, default=4000)
    parser.add_argument("--compact-at", type=int, default=20000)
    parser.add_argument("--mcp-url", default=os.getenv("PILAB_MCP_URL"))
    parser.add_argument("--trace", type=Path, help="Write Lab 11-compatible JSONL trace events to PATH.")
    parser.add_argument(
        "--sandbox",
        choices=("workspace-write", "strict", "read-only"),
        default="workspace-write",
        help="Shell execution sandbox policy.",
    )
    parser.add_argument(
        "--worktree",
        action="store_true",
        help="Enable git worktree isolation for subagent runs when in a git repo.",
    )
    subparsers = parser.add_subparsers(dest="command")
    add_batch_command(subparsers)

    trace_parser = subparsers.add_parser("trace", help="Summarize a JSONL trace and optionally export HTML.")
    trace_parser.add_argument("trace_file", type=Path, help="Path to a .jsonl trace file.")
    trace_parser.add_argument("--html", type=Path, help="Export a standalone offline HTML trace viewer.")

    scan_parser = subparsers.add_parser("scan", help="Run static security scanning on a workspace or file.")
    scan_parser.add_argument(
        "target", nargs="?", type=Path, default=Path("."), help="Workspace or file path."
    )
    return parser


def _run_trace_command(arguments: argparse.Namespace) -> int:
    events = load_trace(arguments.trace_file)
    summary = summarize_trace(events)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if arguments.html is not None:
        out = export_trace_html(arguments.trace_file, arguments.html)
        print(f"Exported offline HTML trace viewer: {out}", file=sys.stderr)
    return 0


def _run_scan_command(arguments: argparse.Namespace) -> int:
    target = arguments.target.resolve()
    report = scan_path(target.parent, target.name) if target.is_file() else scan_path(target)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report["total_findings"] else 0


def run(arguments: argparse.Namespace) -> int:
    if arguments.command == "trace":
        return _run_trace_command(arguments)
    if arguments.command == "scan":
        return _run_scan_command(arguments)
    return run_cli(
        arguments,
        lambda workspace: create_agent(
            AppConfig(
                cwd=workspace,
                model=arguments.model,
                api_key=arguments.api_key,
                api_base=arguments.api_base,
                provider=arguments.provider,
                session=getattr(arguments, "session", None),
                skill=getattr(arguments, "skill", []) or [],
                context_limit=getattr(arguments, "context_limit", 32000),
                output_reserve=getattr(arguments, "output_reserve", 4000),
                compact_at=getattr(arguments, "compact_at", 20000),
                mcp_url=getattr(arguments, "mcp_url", None),
                trace=getattr(arguments, "trace", None),
                sandbox_mode=getattr(arguments, "sandbox", "workspace-write"),
                use_worktree=getattr(arguments, "worktree", False),
            )
        ),
    )


def main() -> None:
    raise SystemExit(run(build_parser().parse_args()))


if __name__ == "__main__":
    main()
