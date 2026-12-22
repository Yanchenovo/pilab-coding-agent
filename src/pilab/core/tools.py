"""Tool definitions, argument schemas, execution, and dispatch."""

from __future__ import annotations

import ast
import contextlib
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

from pilab_support.messages import ToolCall
from pydantic import BaseModel, ConfigDict, Field

IGNORED_DIRS = {".git", ".venv", "__pycache__", "node_modules", "build", ".pilab", ".ruff_cache"}
TIMEOUT_SECONDS = 10
MAX_BASH_OUTPUT = 4000
STRIPPED_ENV_KEYS = {
    "PILAB_API_KEY",
    "DASHSCOPE_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "ROUTER_API_KEY",
}


class FindFilesArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    pattern: str = Field(min_length=1, description="Workspace-relative glob pattern.")


class SearchCodeArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: str = Field(min_length=1, description="Non-empty literal string to search for.")


class ReadArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    path: str = Field(min_length=1, description="File path relative to the workspace.")
    offset: int = Field(default=1, ge=1, description="First line to read, starting at 1.")
    limit: int = Field(default=60, ge=1, le=200, description="Maximum number of lines to return.")


class EditArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    path: str = Field(min_length=1, description="File path relative to the workspace.")
    old_text: str = Field(min_length=1, description="Exact non-empty text to replace once.")
    new_text: str = Field(description="Replacement text.")


class WriteArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    path: str = Field(min_length=1, description="File path relative to the workspace.")
    content: str = Field(description="Complete replacement content, not a patch.")


class BashArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    command: str = Field(min_length=1, description="Non-interactive shell command to execute.")


class OutlineArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    path: str = Field(min_length=1, description="File path relative to the workspace.")


class FindSymbolArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(min_length=1, description="Symbol name or substring to locate.")
    kind: str | None = Field(default=None, description="Optional filter: class, function, method, etc.")
    exact: bool = Field(default=False, description="Match the full symbol name exactly.")


class SecurityScanArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    path: str | None = Field(default=None, description="Optional workspace-relative file or directory path.")


ARGUMENT_MODELS: dict[str, type[BaseModel]] = {
    "find_files": FindFilesArguments,
    "search_code": SearchCodeArguments,
    "read": ReadArguments,
    "outline": OutlineArguments,
    "find_symbol": FindSymbolArguments,
    "security_scan": SecurityScanArguments,
    "edit": EditArguments,
    "write": WriteArguments,
    "bash": BashArguments,
}

READ_ONLY_TOOL_NAMES = {"find_files", "search_code", "read", "outline", "find_symbol", "security_scan"}
LOCAL_TOOL_NAMES = READ_ONLY_TOOL_NAMES | {"edit", "write", "bash"}


def find_files_tool() -> dict[str, object]:
    """Define the find_files tool."""
    return {
        "type": "function",
        "function": {
            "name": "find_files",
            "description": (
                "Find workspace-relative file paths matching a glob such as '*.py' or 'exporters/*.py'."
            ),
            "parameters": FindFilesArguments.model_json_schema(),
        },
    }


def search_code_tool() -> dict[str, object]:
    """Define the search_code tool."""
    return {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": (
                "Find literal text in project files. Returns relative path, line number, matching line, "
                "total match count, and a truncation flag."
            ),
            "parameters": SearchCodeArguments.model_json_schema(),
        },
    }


def read_tool() -> dict[str, object]:
    """Define the read tool with argument schema and pagination instructions."""
    return {
        "type": "function",
        "function": {
            "name": "read",
            "description": (
                "Read numbered UTF-8 lines from a file. Offset is 1-based (default limit 60). "
                "Continue at next_offset until it is null."
            ),
            "parameters": ReadArguments.model_json_schema(),
        },
    }


def edit_tool() -> dict[str, object]:
    """Define the edit tool for exact single-match replacements."""
    return {
        "type": "function",
        "function": {
            "name": "edit",
            "description": (
                "Replace one exact non-empty text match in a workspace file. Reports match_count if "
                "missing or ambiguous. Checks Python syntax; rejected edits leave the file unchanged."
            ),
            "parameters": EditArguments.model_json_schema(),
        },
    }


def write_tool() -> dict[str, object]:
    """Define the write tool with full-file replacement instructions."""
    return {
        "type": "function",
        "function": {
            "name": "write",
            "description": (
                "Write complete content to a workspace file, creating missing parents and overwriting "
                "the file. Checks Python syntax before saving; rejected writes leave the file unchanged."
            ),
            "parameters": WriteArguments.model_json_schema(),
        },
    }


def bash_tool() -> dict[str, object]:
    """Define the bash tool with argument schema."""
    return {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Run a non-interactive shell command in the workspace with a 10-second timeout. "
                "Returns stdout, stderr, exit_code, timed_out, and truncated flags."
            ),
            "parameters": BashArguments.model_json_schema(),
        },
    }


def outline_tool() -> dict[str, object]:
    """Define the outline tool."""
    return {
        "type": "function",
        "function": {
            "name": "outline",
            "description": (
                "Extract classes, functions, and methods from a file using tree-sitter (when installed), "
                "Python AST, or regex fallback."
            ),
            "parameters": OutlineArguments.model_json_schema(),
        },
    }


def find_symbol_tool() -> dict[str, object]:
    """Define the find_symbol tool."""
    return {
        "type": "function",
        "function": {
            "name": "find_symbol",
            "description": "Search workspace symbol definitions (classes, functions, methods, types).",
            "parameters": FindSymbolArguments.model_json_schema(),
        },
    }


def security_scan_tool() -> dict[str, object]:
    """Define the security_scan tool."""
    return {
        "type": "function",
        "function": {
            "name": "security_scan",
            "description": "Scan a file or workspace for hardcoded secrets and risky code patterns.",
            "parameters": SecurityScanArguments.model_json_schema(),
        },
    }


def build_tools() -> list[dict[str, object]]:
    """Return all local tool definitions available in execution mode."""
    return [
        find_files_tool(),
        search_code_tool(),
        read_tool(),
        outline_tool(),
        find_symbol_tool(),
        security_scan_tool(),
        edit_tool(),
        write_tool(),
        bash_tool(),
    ]


def read_only_tools() -> list[dict[str, object]]:
    """Return only read-only local tool definitions."""
    return [
        find_files_tool(),
        search_code_tool(),
        read_tool(),
        outline_tool(),
        find_symbol_tool(),
        security_scan_tool(),
    ]


def validate_call(name: str, arguments: dict[str, object] | str) -> dict[str, object]:
    """Parse and validate tool arguments using the corresponding Pydantic model."""
    model = ARGUMENT_MODELS.get(name)
    if model is None:
        raise ValueError(f"Unknown tool: {name}")
    if isinstance(arguments, str):
        validated = model.model_validate_json(arguments)
    elif isinstance(arguments, dict):
        validated = model.model_validate(arguments)
    else:
        raise ValueError(f"Invalid arguments type: {type(arguments)}")
    return validated.model_dump()


def resolve_file(root: Path, path: str) -> Path:
    """Resolve a workspace-relative path; reject absolute paths and paths escaping root."""
    if not path or Path(path).is_absolute() or path.startswith(("/", "\\")):
        raise ValueError("Path must stay inside the workspace; use a workspace-relative path.")
    root_resolved = root.resolve()
    target = (root_resolved / path).resolve()
    if not target.is_relative_to(root_resolved):
        raise ValueError("Path must stay inside the workspace; use a workspace-relative path.")
    return target


def project_files(root: Path) -> list[Path]:
    """List non-ignored files inside the workspace."""
    root_resolved = root.resolve()
    return sorted(
        p
        for p in root_resolved.rglob("*")
        if p.is_file() and not any(part in IGNORED_DIRS for part in p.relative_to(root_resolved).parts)
    )


def find_files(pattern: str, root: Path) -> dict[str, object]:
    """Find workspace-relative paths matching a glob pattern."""
    if not pattern or Path(pattern).is_absolute() or pattern.startswith(("/", "\\")):
        raise ValueError("Pattern must be workspace-relative.")
    if ".." in Path(pattern).parts:
        raise ValueError("Pattern must not escape the workspace.")
    root_resolved = root.resolve()
    matches: list[str] = []
    for p in project_files(root_resolved):
        rel = p.relative_to(root_resolved)
        if rel.match(pattern) or (pattern.startswith("**/") and rel.match(pattern[3:])):
            matches.append(rel.as_posix())
    return {
        "paths": matches[:30],
        "total": len(matches),
        "truncated": len(matches) > 30,
    }


def _search_with_ripgrep(query: str, root_resolved: Path) -> list[dict[str, object]] | None:
    rg = shutil.which("rg")
    if rg is None:
        return None
    cmd = [rg, "--fixed-strings", "--line-number", "--no-heading", "--color", "never"]
    for ignored in sorted(IGNORED_DIRS):
        cmd.extend(["--glob", f"!{ignored}/**"])
    cmd.extend(["--", query, "."])
    try:
        proc = subprocess.run(
            cmd,
            cwd=root_resolved,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode not in {0, 1}:
        return None
    matches: list[dict[str, object]] = []
    for raw_line in proc.stdout.splitlines():
        parts = raw_line.split(":", 2)
        if len(parts) != 3:
            continue
        rel, line_no, text = parts
        try:
            num = int(line_no)
        except ValueError:
            continue
        matches.append({"path": rel.replace("\\", "/").removeprefix("./"), "line": num, "text": text})
    return matches


def search_code(query: str, root: Path) -> dict[str, object]:
    """Search project text files using ripgrep when available, otherwise pure Python."""
    if not query:
        raise ValueError("Supply a non-empty literal query.")
    root_resolved = root.resolve()
    rg_matches = _search_with_ripgrep(query, root_resolved)
    if rg_matches is not None:
        return {
            "matches": rg_matches[:20],
            "total_matches": len(rg_matches),
            "truncated": len(rg_matches) > 20,
            "engine": "ripgrep",
        }

    matches: list[dict[str, object]] = []
    for p in project_files(root_resolved):
        try:
            lines = p.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
        rel = p.relative_to(root_resolved).as_posix()
        for line_num, text in enumerate(lines, start=1):
            if query in text:
                matches.append({"path": rel, "line": line_num, "text": text})
    return {
        "matches": matches[:20],
        "total_matches": len(matches),
        "truncated": len(matches) > 20,
        "engine": "python",
    }


def read_file(path: str, root: Path, offset: int = 1, limit: int = 60) -> dict[str, object]:
    """Read numbered lines from a workspace file with 1-based offset and limit."""
    target = resolve_file(root, path)
    if not target.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if target.is_dir():
        raise IsADirectoryError(f"Path is a directory, not a file: {path}")

    raw_lines = target.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    total = len(raw_lines)
    if offset > max(total, 1):
        raise ValueError(
            f"Offset {offset} exceeds {total} lines in {path}. "
            "Restart at offset=1 or use an earlier returned next_offset."
        )

    start = offset - 1
    end = min(start + limit, total)
    numbered = [f"{i + 1}: {raw_lines[i].rstrip(chr(13) + chr(10))}" for i in range(start, end)]
    return {
        "path": path,
        "lines": numbered,
        "content": "".join(raw_lines[start:end]),
        "start_line": offset if total else 0,
        "end_line": end,
        "total_lines": total,
        "next_offset": end + 1 if end < total else None,
    }


def edit_file(path: str, old_text: str, new_text: str, root: Path) -> dict[str, object]:
    """Replace one exact non-empty text match in a file, checking Python syntax before saving."""
    if not old_text:
        return {"error": "empty_old_text"}
    target = resolve_file(root, path)
    if not target.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if target.is_dir():
        raise IsADirectoryError(f"Path is a directory, not a file: {path}")

    raw_bytes = target.read_bytes()
    line_ending = "\r\n" if b"\r\n" in raw_bytes else "\n"
    text = raw_bytes.decode("utf-8").replace("\r\n", "\n")
    old_normalized = old_text.replace("\r\n", "\n")
    new_normalized = new_text.replace("\r\n", "\n")

    count = text.count(old_normalized)
    if count != 1:
        return {
            "error": f"Expected 1 exact match in {path}, found {count}.",
            "match_count": count,
            "matches": count,
        }

    updated = text.replace(old_normalized, new_normalized, 1)
    if target.suffix == ".py":
        try:
            ast.parse(updated, filename=path)
        except SyntaxError as exc:
            return {
                "error": f"Syntax error in {path} line {exc.lineno}: {exc.msg}",
                "line": exc.lineno,
                "message": exc.msg,
            }

    out_text = updated.replace("\n", "\r\n") if line_ending == "\r\n" else updated
    target.write_bytes(out_text.encode("utf-8"))
    return {"edited": path, "path": path}


def write_file(path: str, content: str, root: Path) -> dict[str, object]:
    """Write complete content to a workspace file, checking Python syntax before saving."""
    target = resolve_file(root, path)
    if target.is_dir():
        raise IsADirectoryError(f"Path is a directory, not a file: {path}")

    if target.suffix == ".py":
        try:
            ast.parse(content, filename=path)
        except SyntaxError as exc:
            return {
                "error": f"Syntax error in {path} line {exc.lineno}: {exc.msg}",
                "line": exc.lineno,
                "message": exc.msg,
            }

    target.parent.mkdir(parents=True, exist_ok=True)
    out_bytes = content.encode("utf-8")
    target.write_bytes(out_bytes)
    return {"path": path, "bytes_written": len(out_bytes)}


def _get_bash() -> str | None:
    bash = shutil.which("bash")
    if bash:
        return bash
    for candidate in (
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files\Git\usr\bin\bash.exe",
        r"C:\Program Files (x86)\Git\bin\bash.exe",
    ):
        if Path(candidate).is_file():
            return candidate
    return None


def _output_text(value: bytes | str | None) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value or ""


def run_bash(
    command: str,
    root: Path,
    timeout: int = TIMEOUT_SECONDS,
    sandbox_mode: str = "workspace-write",
) -> dict[str, object]:
    """Execute a shell command with policy checks and a bounded timeout."""
    from pilab.core.safety import scan_command

    if sandbox_mode == "read-only":
        return {
            "stdout": "",
            "stderr": "Blocked by read-only sandbox policy.",
            "exit_code": 126,
            "timed_out": False,
            "truncated": False,
            "error": "Shell commands are disabled in read-only sandbox mode.",
        }

    check = scan_command(command, strict=(sandbox_mode == "strict"))
    if check["decision"] == "block":
        return {
            "stdout": "",
            "stderr": f"Blocked by safety policy: {check['findings']}",
            "exit_code": 126,
            "timed_out": False,
            "truncated": False,
            "error": "Command blocked by sandbox safety policy.",
            "policy_findings": check["findings"],
        }

    env = {k: v for k, v in os.environ.items() if k not in STRIPPED_ENV_KEYS}
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["PYTHONIOENCODING"] = "utf-8"

    bash = _get_bash()
    cmd_args: list[str] | str = [bash, "-c", command] if bash else command
    process = subprocess.Popen(
        cmd_args,
        shell=bash is None,
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=os.name != "nt",
    )

    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
            if process.poll() is None:
                process.kill()
        else:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()

    stdout_str = _output_text(stdout)
    stderr_str = _output_text(stderr)
    truncated = len(stdout_str) > MAX_BASH_OUTPUT or len(stderr_str) > MAX_BASH_OUTPUT
    result: dict[str, object] = {
        "stdout": stdout_str[:MAX_BASH_OUTPUT],
        "stderr": stderr_str[:MAX_BASH_OUTPUT],
        "exit_code": None if timed_out else process.returncode,
        "timed_out": timed_out,
        "truncated": truncated,
    }
    if timed_out:
        result["error"] = (
            f"Command timed out after {timeout} seconds. Inspect partial output before retrying."
        )
    return result


def dispatch_tool_call(
    call: ToolCall | dict[str, object],
    root: Path,
    mode: str = "execute",
    allowed_names: set[str] | None = None,
    sandbox_mode: str = "workspace-write",
) -> tuple[dict[str, object], bool]:
    """Validate and execute one local tool call. Returns (result_dict, is_error)."""
    if isinstance(call, ToolCall):
        name = call.name
        arguments = call.arguments
    elif isinstance(call, dict):
        name = str(call.get("name") or call.get("function", {}).get("name", ""))
        arguments = (
            call.get("arguments") if "arguments" in call else call.get("function", {}).get("arguments", {})
        )
    else:
        return {"error": f"Invalid tool call type: {type(call).__name__}"}, True

    if allowed_names is not None and name not in allowed_names:
        return {"error": f"Tool '{name}' is not permitted for this agent."}, True

    if mode != "execute" and name in {"bash", "write", "edit"}:
        return {
            "error": (
                f"Tool '{name}' is not permitted in read-only mode. "
                "Use '/execute --approve' to allow modifications."
            )
        }, True

    try:
        validated_args = validate_call(name, arguments)
    except Exception as exc:
        return {"error": f"Validation error for tool '{name}': {exc}"}, True

    from pilab.core.safety import scan_path
    from pilab.core.symbols import find_symbol, outline_file

    handlers = {
        "find_files": find_files,
        "search_code": search_code,
        "read": read_file,
        "outline": outline_file,
        "find_symbol": find_symbol,
        "security_scan": scan_path,
        "edit": edit_file,
        "write": write_file,
        "bash": lambda **kwargs: run_bash(sandbox_mode=sandbox_mode, **kwargs),
    }
    handler = handlers.get(name)
    if handler is None:
        return {"error": f"Unknown tool: {name}"}, True

    try:
        result = handler(root=root, **validated_args)
        is_error = (
            (result.get("exit_code") != 0 or "error" in result) if name == "bash" else ("error" in result)
        )
        return result, is_error
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        return {"error": str(exc)}, True
    except Exception as exc:
        return {"error": f"Unexpected execution error: {exc}"}, True
