"""Tool registry.

A tool is a Python function plus a JSON schema. Tools declare their schema once
and it is reused both for native tool-calling APIs and for the text-based
fallback protocol used with models that lack tool support.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import Settings

Handler = Callable[..., Any | Awaitable[Any]]


@dataclass
class ToolResult:
    """What a tool hands back to the agent loop."""

    content: str
    ok: bool = True
    # Structured payload for the UI (search hits, file listings, images...).
    data: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def error(cls, message: str) -> ToolResult:
        return cls(content=f"Error: {message}", ok=False)


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Handler
    # Tools that touch the disk, the shell, or the network are flagged so the
    # UI can badge them and the config can withhold them.
    dangerous: bool = False

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    async def run(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        try:
            signature = inspect.signature(self.handler)
            if "ctx" in signature.parameters:
                kwargs = {"ctx": ctx, **kwargs}
            result = self.handler(**kwargs)
            if inspect.isawaitable(result):
                result = await result
        except TypeError as exc:
            return ToolResult.error(f"bad arguments for {self.name}: {exc}")
        except asyncio.TimeoutError:
            return ToolResult.error(f"{self.name} timed out")
        except Exception as exc:  # tools must never crash the agent loop
            return ToolResult.error(f"{self.name} failed: {exc}")
        if isinstance(result, ToolResult):
            return result
        return ToolResult(content=str(result))


@dataclass
class ToolContext:
    """Handed to every tool invocation."""

    settings: Settings
    conversation_id: str = ""
    # Set by the agent; tools like `remember` need it.
    memory: Any = None
    backend: Any = None
    documents: Any = None
    # Set for sub-agent delegation; see tools/delegate.py.
    agent: Any = None
    depth: int = 0
    # Sources touched during this turn, in the order they were first seen.
    # web_search / fetch_url / search_documents append here so the answer can
    # cite them and the UI can list them.
    sources: list[dict[str, Any]] = field(default_factory=list)

    @property
    def workspace(self) -> Path:
        return self.settings.workspace_path

    def cite(self, url: str, title: str = "", kind: str = "web") -> int:
        """Record a source and return its 1-based citation number."""
        for index, existing in enumerate(self.sources, 1):
            if existing["url"] == url:
                return index
        self.sources.append({"url": url, "title": title or url, "kind": kind})
        return len(self.sources)

    def resolve_path(self, raw: str) -> Path:
        """Confine a user/model supplied path to the workspace.

        Absolute paths and `..` traversal are rejected rather than silently
        rewritten, so the model gets an explicit error it can reason about.
        """
        candidate = Path(raw).expanduser()
        root = self.workspace.resolve()
        full = (root / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
        if not full.is_relative_to(root):
            raise PermissionError(
                f"path {raw!r} is outside the workspace ({root}); "
                "move the file there or change tools.workspace in vesti.toml"
            )
        return full


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        *,
        dangerous: bool = False,
    ) -> Callable[[Handler], Handler]:
        def decorator(handler: Handler) -> Handler:
            self._tools[name] = Tool(
                name=name,
                description=description,
                parameters=parameters,
                handler=handler,
                dangerous=dangerous,
            )
            return handler

        return decorator

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def all(self) -> list[Tool]:
        return list(self._tools.values())

    def enabled(self, settings: Settings) -> list[Tool]:
        allowed = set(settings.tools.enabled)
        # Tools that arrived from an MCP server are opt-in as a group, since
        # listing every one by hand defeats the point of connecting a server.
        mcp_prefixes = tuple(f"{name}_" for name in (getattr(settings, "mcp", {}) or {}))
        allow_mcp = getattr(settings.tools, "allow_mcp", False) and mcp_prefixes

        tools = [
            tool
            for tool in self._tools.values()
            if tool.name in allowed
            or (allow_mcp and tool.name.startswith(mcp_prefixes))
        ]
        if not settings.tools.allow_shell:
            tools = [tool for tool in tools if tool.name != "shell"]
        return tools

    def schemas(self, settings: Settings) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self.enabled(settings)]


registry = ToolRegistry()


def obj(**properties: Any) -> dict[str, Any]:
    """Shorthand for a JSON-schema object with all keys optional."""
    return {"type": "object", "properties": properties}


def required(schema: dict[str, Any], *names: str) -> dict[str, Any]:
    return {**schema, "required": list(names)}
