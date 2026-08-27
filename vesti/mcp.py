"""Model Context Protocol client.

Plugins let you add a tool by writing Python. MCP lets you add whole toolsets
by pointing at a server someone else already wrote -- GitHub, Postgres, a
filesystem, Slack, home automation. That is the bigger lever for "no limit on
what it can do", so Vesti speaks MCP as a client.

Two transports:

* **stdio** -- the common case. Vesti launches the server as a subprocess and
  talks JSON-RPC over its pipes.
* **http** -- a streamable HTTP endpoint, for servers you already run.

This is a deliberately small implementation of the protocol: initialize,
tools/list, tools/call. It has no third-party dependency, so `pip install
vesti` does not drag in an SDK you may not use.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
from dataclasses import dataclass, field
from typing import Any

import httpx

log = logging.getLogger("vesti.mcp")

PROTOCOL_VERSION = "2024-11-05"
CLIENT_INFO = {"name": "vesti", "version": "0.1.0"}


class MCPError(RuntimeError):
    """A server was unreachable, or answered with an error."""


@dataclass
class MCPTool:
    name: str          # name as the server knows it
    description: str
    schema: dict[str, Any]
    server: str        # which configured server it came from


class MCPConnection:
    """One connection to one MCP server."""

    def __init__(self, name: str, config: dict[str, Any], timeout: float = 60.0):
        self.name = name
        self.config = config
        self.timeout = timeout
        self.tools: list[MCPTool] = []
        self._process: asyncio.subprocess.Process | None = None
        self._client: httpx.AsyncClient | None = None
        self._counter = 0
        self._lock = asyncio.Lock()
        self._session_id = ""

    @property
    def transport(self) -> str:
        if self.config.get("url"):
            return "http"
        return "stdio"

    # ---- lifecycle -----------------------------------------------------

    async def connect(self) -> None:
        if self.transport == "stdio":
            await self._start_process()
        else:
            self._client = httpx.AsyncClient(timeout=self.timeout)

        result = await self._request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": CLIENT_INFO,
            },
        )
        # The spec requires this acknowledgement before any other call.
        await self._notify("notifications/initialized")
        log.info(
            "connected to MCP server %r (%s)",
            self.name,
            (result.get("serverInfo") or {}).get("name", "unknown"),
        )
        await self.refresh_tools()

    async def _start_process(self) -> None:
        command = self.config.get("command")
        if not command:
            raise MCPError(f"server {self.name!r} has no `command` and no `url`")
        if not shutil.which(command):
            raise MCPError(
                f"server {self.name!r}: {command!r} is not on PATH. "
                "Install it, or give the full path in vesti.toml."
            )
        env = {**os.environ, **(self.config.get("env") or {})}
        try:
            self._process = await asyncio.create_subprocess_exec(
                command,
                *(self.config.get("args") or []),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                cwd=self.config.get("cwd") or None,
            )
        except OSError as exc:
            raise MCPError(f"could not start server {self.name!r}: {exc}") from exc

    async def close(self) -> None:
        if self._process and self._process.returncode is None:
            self._process.terminate()
            try:
                await asyncio.wait_for(self._process.wait(), timeout=5)
            except asyncio.TimeoutError:
                self._process.kill()
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    # ---- protocol ------------------------------------------------------

    def _next_id(self) -> int:
        self._counter += 1
        return self._counter

    async def _request(self, method: str, params: dict[str, Any] | None = None) -> dict:
        message = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": method,
            "params": params or {},
        }
        async with self._lock:
            if self.transport == "stdio":
                payload = await self._roundtrip_stdio(message)
            else:
                payload = await self._roundtrip_http(message)
        if "error" in payload:
            error = payload["error"]
            raise MCPError(
                f"{self.name}: {error.get('message', 'unknown error')} "
                f"(code {error.get('code')})"
            )
        return payload.get("result", {})

    async def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        message = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        async with self._lock:
            if self.transport == "stdio":
                await self._write(message)
            else:
                await self._post(message)

    async def _write(self, message: dict[str, Any]) -> None:
        if not self._process or not self._process.stdin:
            raise MCPError(f"{self.name}: server is not running")
        line = json.dumps(message) + "\n"
        self._process.stdin.write(line.encode())
        await self._process.stdin.drain()

    async def _roundtrip_stdio(self, message: dict[str, Any]) -> dict:
        await self._write(message)
        assert self._process and self._process.stdout
        while True:
            try:
                raw = await asyncio.wait_for(
                    self._process.stdout.readline(), timeout=self.timeout
                )
            except asyncio.TimeoutError as exc:
                raise MCPError(f"{self.name}: timed out waiting for a reply") from exc
            if not raw:
                stderr = b""
                if self._process.stderr:
                    try:
                        stderr = await asyncio.wait_for(
                            self._process.stderr.read(2000), timeout=1
                        )
                    except asyncio.TimeoutError:
                        pass
                raise MCPError(
                    f"{self.name}: server exited. "
                    f"{stderr.decode('utf-8', 'replace')[:400]}"
                )
            try:
                payload = json.loads(raw.decode("utf-8", "replace"))
            except json.JSONDecodeError:
                continue  # servers sometimes log to stdout; skip non-JSON lines
            # Ignore notifications and replies to other ids.
            if payload.get("id") == message["id"]:
                return payload

    async def _post(self, message: dict[str, Any]) -> httpx.Response:
        assert self._client
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **(self.config.get("headers") or {}),
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        try:
            response = await self._client.post(
                self.config["url"], json=message, headers=headers
            )
        except httpx.HTTPError as exc:
            raise MCPError(f"{self.name}: {exc}") from exc
        if response.status_code >= 400:
            raise MCPError(
                f"{self.name}: HTTP {response.status_code} {response.text[:300]}"
            )
        if session := response.headers.get("Mcp-Session-Id"):
            self._session_id = session
        return response

    async def _roundtrip_http(self, message: dict[str, Any]) -> dict:
        response = await self._post(message)
        body = response.text.strip()
        if not body:
            return {}
        # A streamable-HTTP server may answer with SSE framing.
        if body.startswith(("event:", "data:")):
            for line in body.splitlines():
                if line.startswith("data:"):
                    try:
                        payload = json.loads(line[5:].strip())
                    except json.JSONDecodeError:
                        continue
                    if payload.get("id") == message["id"]:
                        return payload
            return {}
        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise MCPError(f"{self.name}: unparseable reply") from exc

    # ---- tools ---------------------------------------------------------

    async def refresh_tools(self) -> list[MCPTool]:
        result = await self._request("tools/list")
        self.tools = [
            MCPTool(
                name=tool["name"],
                description=tool.get("description", "") or f"{tool['name']} (via {self.name})",
                schema=tool.get("inputSchema") or {"type": "object", "properties": {}},
                server=self.name,
            )
            for tool in result.get("tools", [])
            if tool.get("name")
        ]
        return self.tools

    async def call(self, tool: str, arguments: dict[str, Any]) -> str:
        result = await self._request(
            "tools/call", {"name": tool, "arguments": arguments or {}}
        )
        text = _flatten_content(result.get("content", []))
        if result.get("isError"):
            raise MCPError(text or f"{tool} failed")
        return text


def _flatten_content(content: Any) -> str:
    """MCP returns a list of typed content blocks; render them as text."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return json.dumps(content) if content else ""
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            parts.append(str(block))
            continue
        kind = block.get("type")
        if kind == "text":
            parts.append(block.get("text", ""))
        elif kind == "resource":
            resource = block.get("resource") or {}
            parts.append(resource.get("text") or resource.get("uri", ""))
        elif kind == "image":
            parts.append(f"[image: {block.get('mimeType', 'image')}]")
        else:
            parts.append(json.dumps(block))
    return "\n".join(part for part in parts if part).strip()


@dataclass
class MCPManager:
    """Connects to every configured server and registers their tools."""

    settings: Any
    connections: dict[str, MCPConnection] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)

    async def start(self) -> dict[str, Any]:
        """Connect to all configured servers. Returns a report."""
        servers = getattr(self.settings, "mcp", {}) or {}
        registered: list[str] = []
        for name, config in servers.items():
            if not config.get("enabled", True):
                continue
            connection = MCPConnection(name, config, timeout=self.settings.request_timeout)
            try:
                await connection.connect()
            except Exception as exc:
                # One unreachable server must not stop the others.
                self.failures[name] = str(exc)
                log.warning("MCP server %r unavailable: %s", name, exc)
                await connection.close()
                continue
            self.connections[name] = connection
            registered.extend(self._register(connection))
        return {
            "connected": sorted(self.connections),
            "failed": self.failures,
            "tools": registered,
        }

    def _register(self, connection: MCPConnection) -> list[str]:
        from .tools.base import Tool, ToolResult, registry

        names = []
        for tool in connection.tools:
            # Namespaced so two servers can both expose a "search" tool.
            local_name = f"{connection.name}_{tool.name}"

            def make_handler(server: MCPConnection, remote: str):
                async def handler(**kwargs: Any) -> ToolResult:
                    kwargs.pop("ctx", None)
                    try:
                        output = await server.call(remote, kwargs)
                    except MCPError as exc:
                        return ToolResult.error(str(exc))
                    return ToolResult(
                        content=output or "(no output)",
                        data={"server": server.name, "tool": remote},
                    )

                return handler

            registry._tools[local_name] = Tool(
                name=local_name,
                description=f"{tool.description} (via the {connection.name} MCP server)",
                parameters=tool.schema,
                handler=make_handler(connection, tool.name),
                dangerous=True,
            )
            names.append(local_name)
        return names

    async def stop(self) -> None:
        for connection in self.connections.values():
            try:
                await connection.close()
            except Exception:
                log.exception("error closing MCP server %r", connection.name)
        self.connections.clear()

    def status(self) -> dict[str, Any]:
        return {
            "servers": {
                name: {
                    "transport": connection.transport,
                    "tools": [tool.name for tool in connection.tools],
                }
                for name, connection in self.connections.items()
            },
            "failed": self.failures,
        }
