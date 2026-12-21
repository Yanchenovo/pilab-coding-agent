"""MCP client management for tool discovery, capabilities, and dispatch."""

from __future__ import annotations

import asyncio
import contextlib
import json
from dataclasses import dataclass
from threading import Event, Thread
from typing import Any

import jsonschema
from fastmcp import Client
from pilab_support.messages import ToolCall


@dataclass(slots=True)
class DiscoveredMCPTool:
    exposed_name: str
    server_name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(slots=True)
class DiscoveredMCPResource:
    uri: str
    name: str
    description: str


@dataclass(slots=True)
class DiscoveredMCPPrompt:
    name: str
    description: str
    arguments: list[dict[str, Any]]


class MCPManager:
    """Manage a persistent FastMCP Client connection on a background event loop."""

    def __init__(self, url: str, reserved_names: set[str], connect_timeout: float = 15.0) -> None:
        self.url = url
        self.reserved_names = set(reserved_names)
        self.connect_timeout = connect_timeout

        self.connected: bool = False
        self.connection_error: str | None = None
        self.tools: list[DiscoveredMCPTool] = []
        self.tool_by_exposed: dict[str, DiscoveredMCPTool] = {}
        self.resources: list[DiscoveredMCPResource] = []
        self.prompts: list[DiscoveredMCPPrompt] = []

        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: Thread | None = None
        self._client: Client | None = None
        self._ready = Event()
        self._closed = False

        self._start()

    def _start(self) -> None:
        def _runner() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            self._ready.set()
            try:
                loop.run_forever()
            finally:
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                loop.close()

        self._thread = Thread(target=_runner, name="pilab-mcp-loop", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=5.0)

        try:
            self._run_coro(self._connect_async(), timeout=self.connect_timeout)
            self.connected = True
        except Exception as exc:
            self.connected = False
            self.connection_error = f"MCP service unavailable at {self.url}: {type(exc).__name__}: {exc}"
            self.close()

    def _run_coro(self, coro: Any, timeout: float = 30.0) -> Any:
        if self._loop is None or self._loop.is_closed():
            raise RuntimeError("MCP event loop is not running.")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=timeout)

    async def _connect_async(self) -> None:
        client = Client(self.url)
        await client.__aenter__()
        self._client = client

        try:
            raw_tools = await client.list_tools()
        except Exception:
            await client.__aexit__(None, None, None)
            self._client = None
            raise

        used_names = set(self.reserved_names)
        if self._supports_resources():
            used_names.add("mcp_read_resource")
        if self._supports_prompts():
            used_names.add("mcp_get_prompt")

        for item in raw_tools:
            server_name = item.name
            exposed_name = self._unique_name(server_name, used_names)
            used_names.add(exposed_name)

            schema = getattr(item, "input_schema", None)
            if schema is None:
                schema = getattr(item, "inputSchema", None)
            if not isinstance(schema, dict):
                schema = {"type": "object", "properties": {}}

            discovered = DiscoveredMCPTool(
                exposed_name=exposed_name,
                server_name=server_name,
                description=getattr(item, "description", None) or f"MCP tool '{server_name}'.",
                input_schema=schema,
            )
            self.tools.append(discovered)
            self.tool_by_exposed[exposed_name] = discovered

        try:
            raw_resources = await client.list_resources()
            for r in raw_resources:
                self.resources.append(
                    DiscoveredMCPResource(
                        uri=str(r.uri),
                        name=getattr(r, "name", "") or str(r.uri),
                        description=getattr(r, "description", "") or "",
                    )
                )
        except Exception:
            self.resources = []

        try:
            raw_prompts = await client.list_prompts()
            for p in raw_prompts:
                args_info = [
                    {
                        "name": a.name,
                        "description": getattr(a, "description", "") or "",
                        "required": bool(getattr(a, "required", False)),
                    }
                    for a in (getattr(p, "arguments", None) or [])
                ]
                self.prompts.append(
                    DiscoveredMCPPrompt(
                        name=p.name,
                        description=getattr(p, "description", "") or "",
                        arguments=args_info,
                    )
                )
        except Exception:
            self.prompts = []

    @staticmethod
    def _supports_resources() -> bool:
        return True

    @staticmethod
    def _supports_prompts() -> bool:
        return True

    @staticmethod
    def _unique_name(base_name: str, used: set[str]) -> str:
        if base_name not in used:
            return base_name
        candidate = f"mcp_{base_name}"
        suffix = 2
        while candidate in used:
            candidate = f"mcp_{base_name}_{suffix}"
            suffix += 1
        return candidate

    def tool_definitions(self) -> list[dict[str, object]]:
        """Build Chat Completions function definitions for discovered MCP tools and capabilities."""
        if not self.connected:
            return []
        defs: list[dict[str, object]] = [
            {
                "type": "function",
                "function": {
                    "name": tool.exposed_name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                },
            }
            for tool in self.tools
        ]
        if self.resources:
            defs.append(
                {
                    "type": "function",
                    "function": {
                        "name": "mcp_read_resource",
                        "description": "Read an advertised MCP resource by its URI.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "uri": {"type": "string", "description": "Listed MCP resource URI."}
                            },
                            "required": ["uri"],
                            "additionalProperties": False,
                        },
                    },
                }
            )
        if self.prompts:
            defs.append(
                {
                    "type": "function",
                    "function": {
                        "name": "mcp_get_prompt",
                        "description": (
                            "Fetch an advertised MCP prompt template by name and optional arguments."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string", "description": "Listed MCP prompt name."},
                                "arguments": {
                                    "type": "object",
                                    "additionalProperties": {"type": "string"},
                                    "description": "Optional key-value prompt arguments.",
                                },
                            },
                            "required": ["name"],
                            "additionalProperties": False,
                        },
                    },
                }
            )
        return defs

    def handles_tool(self, name: str) -> bool:
        if not self.connected:
            return False
        if name in self.tool_by_exposed:
            return True
        if name == "mcp_read_resource" and bool(self.resources):
            return True
        return name == "mcp_get_prompt" and bool(self.prompts)

    def dispatch(self, call: ToolCall) -> tuple[dict[str, object], bool]:
        """Validate arguments and dispatch one MCP tool, resource, or prompt call."""
        if not self.connected or self._client is None:
            return {"error": self.connection_error or f"MCP service unavailable at {self.url}."}, True

        raw_args = call.arguments
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                return {"error": f"Invalid JSON arguments for '{call.name}': {exc}"}, True
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            return {"error": f"Invalid arguments type for '{call.name}': {type(raw_args).__name__}"}, True

        if not isinstance(args, dict):
            return {"error": f"Arguments for '{call.name}' must be an object."}, True

        if call.name == "mcp_read_resource":
            uri = args.get("uri")
            if not isinstance(uri, str) or not uri.strip():
                return {"error": "Validation error: 'uri' must be a non-empty string."}, True
            try:
                contents = self._run_coro(self._client.read_resource(uri), timeout=30.0)
                blocks = [
                    {
                        "uri": str(getattr(c, "uri", uri)),
                        "text": getattr(c, "text", None),
                        "mime_type": getattr(c, "mime_type", None) or getattr(c, "mimeType", None),
                    }
                    for c in contents
                ]
                return {"uri": uri, "contents": blocks}, False
            except Exception as exc:
                return {"error": f"MCP read_resource error for '{uri}': {exc}"}, True

        if call.name == "mcp_get_prompt":
            prompt_name = args.get("name")
            prompt_args = args.get("arguments")
            if not isinstance(prompt_name, str) or not prompt_name.strip():
                return {"error": "Validation error: 'name' must be a non-empty string."}, True
            if prompt_args is not None and not isinstance(prompt_args, dict):
                return {"error": "Validation error: 'arguments' must be an object of strings."}, True
            try:
                res = self._run_coro(
                    self._client.get_prompt(prompt_name, prompt_args or {}),
                    timeout=30.0,
                )
                msgs = []
                for msg in res.messages:
                    content = getattr(msg, "content", None)
                    text = getattr(content, "text", None) if content is not None else None
                    if text is None and content is not None:
                        text = str(content)
                    msgs.append({"role": getattr(msg, "role", "user"), "text": text or ""})
                return {"name": prompt_name, "messages": msgs}, False
            except Exception as exc:
                return {"error": f"MCP get_prompt error for '{prompt_name}': {exc}"}, True

        discovered = self.tool_by_exposed.get(call.name)
        if discovered is None:
            return {"error": f"Unknown MCP tool: {call.name}"}, True

        try:
            jsonschema.validate(instance=args, schema=discovered.input_schema)
        except jsonschema.ValidationError as exc:
            return {"error": f"Validation error for MCP tool '{call.name}': {exc.message}"}, True

        try:
            result = self._run_coro(
                self._client.call_tool(discovered.server_name, args, raise_on_error=False),
                timeout=60.0,
            )
            text_blocks = [
                block.text
                for block in (result.content or [])
                if getattr(block, "type", None) == "text" and hasattr(block, "text")
            ]
            payload: dict[str, object] = {
                "is_error": bool(result.is_error),
                "data": result.structured_content,
                "text": text_blocks,
            }
            return payload, bool(result.is_error)
        except Exception as exc:
            return {"error": f"MCP tool call failed for '{discovered.server_name}': {exc}"}, True

    def prompt_summary(self) -> str:
        """Render a concise summary of MCP connection, resources, and prompts for the system prompt."""
        if not self.connected:
            if self.connection_error:
                return (
                    f"MCP Connection Status: UNAVAILABLE ({self.connection_error}). "
                    "Inform the user if the task requires this service; local tools remain available."
                )
            return ""

        sections: list[str] = [f"Connected MCP Server: {self.url}"]
        if self.tools:
            lines = [f"- {t.exposed_name}: {t.description}" for t in self.tools]
            sections.append("Available MCP tools:\n" + "\n".join(lines))
        if self.resources:
            lines = [f"- {r.uri} ({r.name}): {r.description}" for r in self.resources]
            sections.append("Available MCP resources (read with mcp_read_resource):\n" + "\n".join(lines))
        if self.prompts:
            lines = []
            for p in self.prompts:
                arg_names = ", ".join(f"{a['name']}{'*' if a['required'] else ''}" for a in p.arguments)
                lines.append(f"- {p.name}({arg_names}): {p.description}")
            sections.append("Available MCP prompts (fetch with mcp_get_prompt):\n" + "\n".join(lines))
        return "\n\n".join(sections)

    def close(self) -> None:
        """Close the MCP client connection and stop its background event loop."""
        if self._closed:
            return
        self._closed = True
        if self._loop is not None and not self._loop.is_closed():
            if self._client is not None:
                with contextlib.suppress(Exception):
                    self._run_coro(self._client.__aexit__(None, None, None), timeout=5.0)
                self._client = None
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self.connected = False
