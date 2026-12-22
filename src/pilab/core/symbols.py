"""Symbol indexing with optional tree-sitter support and stdlib AST/regex fallbacks."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from pilab.core.tools import project_files, resolve_file

try:
    import tree_sitter_python as tspython  # type: ignore[import-not-found]
    from tree_sitter import Language, Parser  # type: ignore[import-not-found]

    _PY_TS_PARSER: Parser | None = Parser(Language(tspython.language()))
except Exception:
    _PY_TS_PARSER = None

_GENERIC_PATTERNS: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    ".js": [
        ("class", re.compile(r"^\s*(?:export\s+)?class\s+([A-Za-z_]\w*)")),
        ("function", re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_]\w*)")),
        ("function", re.compile(r"^\s*(?:export\s+)?const\s+([A-Za-z_]\w*)\s*=\s*(?:async\s*)?\(")),
    ],
    ".ts": [
        ("class", re.compile(r"^\s*(?:export\s+)?class\s+([A-Za-z_]\w*)")),
        ("interface", re.compile(r"^\s*(?:export\s+)?interface\s+([A-Za-z_]\w*)")),
        ("function", re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_]\w*)")),
        ("function", re.compile(r"^\s*(?:export\s+)?const\s+([A-Za-z_]\w*)\s*=\s*(?:async\s*)?\(")),
    ],
    ".go": [
        ("type", re.compile(r"^\s*type\s+([A-Za-z_]\w*)\s+(?:struct|interface)\b")),
        ("function", re.compile(r"^\s*func\s+(?:\([^)]*\)\s+)?([A-Za-z_]\w*)\s*\(")),
    ],
    ".rs": [
        ("struct", re.compile(r"^\s*(?:pub\s+)?struct\s+([A-Za-z_]\w*)")),
        ("enum", re.compile(r"^\s*(?:pub\s+)?enum\s+([A-Za-z_]\w*)")),
        ("trait", re.compile(r"^\s*(?:pub\s+)?trait\s+([A-Za-z_]\w*)")),
        ("function", re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z_]\w*)")),
    ],
    ".c": [
        ("function", re.compile(r"^[A-Za-z_][\w\s\*]*\b([A-Za-z_]\w*)\s*\([^;]*\)\s*\{?\s*$")),
    ],
    ".h": [
        ("function", re.compile(r"^[A-Za-z_][\w\s\*]*\b([A-Za-z_]\w*)\s*\([^;]*\)\s*;")),
    ],
}
_GENERIC_PATTERNS[".tsx"] = _GENERIC_PATTERNS[".ts"]
_GENERIC_PATTERNS[".jsx"] = _GENERIC_PATTERNS[".js"]
_GENERIC_PATTERNS[".cpp"] = _GENERIC_PATTERNS[".c"]


def _extract_python_ts(source: bytes, rel_path: str) -> list[dict[str, object]]:
    assert _PY_TS_PARSER is not None
    tree = _PY_TS_PARSER.parse(source)
    symbols: list[dict[str, object]] = []
    lines = source.decode("utf-8", errors="replace").splitlines()

    def walk(node: object, parent_class: str | None = None) -> None:
        node_type = node.type  # type: ignore[attr-defined]
        if node_type in {"class_definition", "function_definition"}:
            name_node = node.child_by_field_name("name")  # type: ignore[attr-defined]
            if name_node is not None:
                name = source[name_node.start_byte : name_node.end_byte].decode("utf-8", errors="replace")
                start_line = node.start_point[0] + 1  # type: ignore[attr-defined]
                end_line = node.end_point[0] + 1  # type: ignore[attr-defined]
                kind = (
                    "class" if node_type == "class_definition" else ("method" if parent_class else "function")
                )
                sig = lines[start_line - 1].strip() if 0 <= start_line - 1 < len(lines) else name
                symbols.append(
                    {
                        "path": rel_path,
                        "name": name,
                        "qualified_name": f"{parent_class}.{name}" if parent_class else name,
                        "kind": kind,
                        "line": start_line,
                        "end_line": end_line,
                        "signature": sig,
                    }
                )
                next_parent = name if node_type == "class_definition" else parent_class
                for child in node.children:  # type: ignore[attr-defined]
                    walk(child, next_parent)
                return
        for child in node.children:  # type: ignore[attr-defined]
            walk(child, parent_class)

    walk(tree.root_node)
    return symbols


def _extract_python_ast(text: str, rel_path: str) -> list[dict[str, object]]:
    tree = ast.parse(text, filename=rel_path)
    lines = text.splitlines()
    symbols: list[dict[str, object]] = []

    def walk(body: list[ast.stmt], parent_class: str | None = None) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                sig = lines[node.lineno - 1].strip() if 0 <= node.lineno - 1 < len(lines) else node.name
                symbols.append(
                    {
                        "path": rel_path,
                        "name": node.name,
                        "qualified_name": f"{parent_class}.{node.name}" if parent_class else node.name,
                        "kind": "class",
                        "line": node.lineno,
                        "end_line": getattr(node, "end_lineno", node.lineno),
                        "signature": sig,
                    }
                )
                walk(node.body, node.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                sig = lines[node.lineno - 1].strip() if 0 <= node.lineno - 1 < len(lines) else node.name
                kind = "method" if parent_class else "function"
                symbols.append(
                    {
                        "path": rel_path,
                        "name": node.name,
                        "qualified_name": f"{parent_class}.{node.name}" if parent_class else node.name,
                        "kind": kind,
                        "line": node.lineno,
                        "end_line": getattr(node, "end_lineno", node.lineno),
                        "signature": sig,
                    }
                )

    walk(tree.body)
    return symbols


def _extract_regex(text: str, suffix: str, rel_path: str) -> list[dict[str, object]]:
    patterns = _GENERIC_PATTERNS.get(suffix.lower())
    if not patterns:
        return []
    symbols: list[dict[str, object]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        for kind, regex in patterns:
            match = regex.match(line)
            if match:
                name = match.group(1)
                if name in {"if", "for", "while", "switch", "return", "catch"}:
                    continue
                symbols.append(
                    {
                        "path": rel_path,
                        "name": name,
                        "qualified_name": name,
                        "kind": kind,
                        "line": line_no,
                        "end_line": line_no,
                        "signature": line.strip(),
                    }
                )
                break
    return symbols


def outline_file(path: str, root: Path) -> dict[str, object]:
    """Return structured symbol outline for a workspace file."""
    target = resolve_file(root, path)
    if not target.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if target.is_dir():
        raise IsADirectoryError(f"Path is a directory, not a file: {path}")

    rel = target.relative_to(root.resolve()).as_posix()
    raw = target.read_bytes()
    if target.suffix == ".py":
        if _PY_TS_PARSER is not None:
            symbols = _extract_python_ts(raw, rel)
            engine = "tree-sitter"
        else:
            text = raw.decode("utf-8", errors="replace")
            try:
                symbols = _extract_python_ast(text, rel)
                engine = "ast"
            except SyntaxError as exc:
                return {"error": f"Syntax error in {path} line {exc.lineno}: {exc.msg}", "engine": "ast"}
    else:
        text = raw.decode("utf-8", errors="replace")
        symbols = _extract_regex(text, target.suffix, rel)
        engine = "regex"

    return {
        "path": rel,
        "engine": engine,
        "symbols": symbols,
        "total": len(symbols),
    }


def find_symbol(
    name: str,
    root: Path,
    *,
    kind: str | None = None,
    exact: bool = False,
) -> dict[str, object]:
    """Search for symbol definitions across the workspace."""
    if not name:
        raise ValueError("Supply a non-empty symbol name.")
    root_resolved = root.resolve()
    query = name.lower()
    matches: list[dict[str, object]] = []
    engines_used: set[str] = set()

    for file_path in project_files(root_resolved):
        if file_path.suffix.lower() not in {".py", *_GENERIC_PATTERNS.keys()}:
            continue
        rel = file_path.relative_to(root_resolved).as_posix()
        try:
            result = outline_file(rel, root_resolved)
        except (OSError, UnicodeDecodeError, ValueError):
            continue
        if "error" in result:
            continue
        engines_used.add(str(result.get("engine", "unknown")))
        symbols = result.get("symbols")
        if not isinstance(symbols, list):
            continue
        for sym in symbols:
            if not isinstance(sym, dict):
                continue
            sym_kind = str(sym.get("kind", ""))
            if kind and sym_kind != kind:
                continue
            sym_name = str(sym.get("name", ""))
            qname = str(sym.get("qualified_name", ""))
            matched = (
                sym_name.lower() == query or qname.lower() == query
                if exact
                else query in sym_name.lower() or query in qname.lower()
            )
            if matched:
                matches.append(sym)

    return {
        "query": name,
        "engines": sorted(engines_used),
        "matches": matches[:30],
        "total": len(matches),
        "truncated": len(matches) > 30,
    }
