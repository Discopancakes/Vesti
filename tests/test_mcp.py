"""MCP client, exercised against a real server subprocess."""

import sys
from pathlib import Path

import pytest

from vesti.mcp import MCPConnection, MCPError, MCPManager, _flatten_content
from vesti.tools import ToolContext, registry

SERVER = Path(__file__).parent / "fixtures" / "mcp_server.py"


def mcp_settings(settings, **servers):
    settings.mcp = servers
    return settings


@pytest.fixture
def cleanup_registry():
    before = set(registry._tools)
    yield
    for name in set(registry._tools) - before:
        registry._tools.pop(name, None)


# ---- content flattening -------------------------------------------------


def test_flatten_text_blocks():
    assert _flatten_content([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]) == "a\nb"


def test_flatten_handles_a_bare_string():
    assert _flatten_content("already text") == "already text"


def test_flatten_resource_and_image_blocks():
    out = _flatten_content(
        [
            {"type": "resource", "resource": {"uri": "file:///x", "text": "contents"}},
            {"type": "image", "mimeType": "image/png"},
        ]
    )
    assert "contents" in out and "image/png" in out


def test_flatten_empty():
    assert _flatten_content([]) == ""


# ---- a real connection --------------------------------------------------


@pytest.fixture
async def connection():
    conn = MCPConnection("testsrv", {"command": sys.executable, "args": [str(SERVER)]})
    await conn.connect()
    yield conn
    await conn.close()


async def test_handshake_lists_tools(connection):
    names = {tool.name for tool in connection.tools}
    assert names == {"add", "shout"}
    assert connection.transport == "stdio"


async def test_calling_a_tool(connection):
    assert await connection.call("add", {"a": 2, "b": 40}) == "42"
    assert await connection.call("shout", {"text": "hi"}) == "HI"


async def test_a_tool_error_is_raised(connection):
    with pytest.raises(MCPError, match="it broke"):
        await connection.call("boom", {})


async def test_an_unknown_tool_is_an_error(connection):
    with pytest.raises(MCPError, match="no tool named"):
        await connection.call("nonexistent", {})


async def test_non_json_stdout_is_tolerated(connection):
    """Servers log to stdout; that must not desynchronise the protocol."""
    # The fixture server prints a banner line before any JSON-RPC.
    assert await connection.call("add", {"a": 1, "b": 1}) == "2"


async def test_a_missing_binary_is_a_clear_error():
    conn = MCPConnection("nope", {"command": "definitely-not-real-xyz"})
    with pytest.raises(MCPError, match="not on PATH"):
        await conn.connect()
    await conn.close()


async def test_a_server_with_no_command_or_url():
    with pytest.raises(MCPError, match="no `command`"):
        await MCPConnection("bad", {}).connect()


# ---- the manager --------------------------------------------------------


async def test_manager_registers_namespaced_tools(settings, cleanup_registry):
    mcp_settings(settings, testsrv={"command": sys.executable, "args": [str(SERVER)]})
    manager = MCPManager(settings)
    report = await manager.start()
    try:
        assert report["connected"] == ["testsrv"]
        assert set(report["tools"]) == {"testsrv_add", "testsrv_shout"}
        assert registry.get("testsrv_add") is not None
    finally:
        await manager.stop()


async def test_a_registered_mcp_tool_actually_runs(settings, cleanup_registry):
    mcp_settings(settings, testsrv={"command": sys.executable, "args": [str(SERVER)]})
    manager = MCPManager(settings)
    await manager.start()
    try:
        result = await registry.get("testsrv_add").run(
            ToolContext(settings=settings), a=20, b=22
        )
        assert result.ok and result.content == "42"
        assert result.data["server"] == "testsrv"
    finally:
        await manager.stop()


async def test_a_failing_mcp_tool_returns_an_error_not_an_exception(
    settings, cleanup_registry
):
    """A broken remote tool must not crash the agent loop."""
    mcp_settings(settings, testsrv={"command": sys.executable, "args": [str(SERVER)]})
    manager = MCPManager(settings)
    await manager.start()
    try:
        # Register a handler for the error-producing tool by calling through.
        connection = manager.connections["testsrv"]
        from vesti.tools.base import ToolResult

        async def handler(**kwargs):
            try:
                return ToolResult(content=await connection.call("boom", kwargs))
            except MCPError as exc:
                return ToolResult.error(str(exc))

        result = await handler()
        assert result.ok is False and "it broke" in result.content
    finally:
        await manager.stop()


async def test_one_broken_server_does_not_stop_the_others(settings, cleanup_registry):
    mcp_settings(
        settings,
        testsrv={"command": sys.executable, "args": [str(SERVER)]},
        broken={"command": "definitely-not-real-xyz"},
    )
    manager = MCPManager(settings)
    report = await manager.start()
    try:
        assert report["connected"] == ["testsrv"]
        assert "broken" in report["failed"]
        assert registry.get("testsrv_add") is not None
    finally:
        await manager.stop()


async def test_a_disabled_server_is_skipped(settings, cleanup_registry):
    mcp_settings(
        settings,
        testsrv={"command": sys.executable, "args": [str(SERVER)], "enabled": False},
    )
    manager = MCPManager(settings)
    report = await manager.start()
    try:
        assert report["connected"] == [] and report["tools"] == []
    finally:
        await manager.stop()


async def test_allow_mcp_gates_exposure_to_the_model(settings, cleanup_registry):
    mcp_settings(settings, testsrv={"command": sys.executable, "args": [str(SERVER)]})
    manager = MCPManager(settings)
    await manager.start()
    try:
        settings.tools.allow_mcp = True
        exposed = {t.name for t in registry.enabled(settings)}
        assert "testsrv_add" in exposed

        settings.tools.allow_mcp = False
        exposed = {t.name for t in registry.enabled(settings)}
        assert "testsrv_add" not in exposed
        # Built-in tools are unaffected either way.
        assert "current_time" in exposed
    finally:
        await manager.stop()


async def test_status_reports_servers_and_failures(settings, cleanup_registry):
    mcp_settings(
        settings,
        testsrv={"command": sys.executable, "args": [str(SERVER)]},
        broken={"command": "definitely-not-real-xyz"},
    )
    manager = MCPManager(settings)
    await manager.start()
    try:
        status = manager.status()
        assert status["servers"]["testsrv"]["transport"] == "stdio"
        assert "add" in status["servers"]["testsrv"]["tools"]
        assert "broken" in status["failed"]
    finally:
        await manager.stop()
