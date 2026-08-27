#!/usr/bin/env python3
"""A minimal but real MCP server over stdio, for testing the client."""
import json
import sys

TOOLS = [
    {
        "name": "add",
        "description": "Add two numbers together.",
        "inputSchema": {
            "type": "object",
            "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
            "required": ["a", "b"],
        },
    },
    {
        "name": "shout",
        "description": "Uppercase some text.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    },
]

def reply(msg_id, result):
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg_id, "result": result}) + "\n")
    sys.stdout.flush()

def error(msg_id, message):
    sys.stdout.write(json.dumps(
        {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32000, "message": message}}) + "\n")
    sys.stdout.flush()

# Servers commonly log to stdout; the client must tolerate it.
sys.stdout.write("starting test mcp server\n")
sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method, msg_id = msg.get("method"), msg.get("id")
    if method == "initialize":
        reply(msg_id, {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                       "serverInfo": {"name": "test-server", "version": "1.0"}})
    elif method == "notifications/initialized":
        pass
    elif method == "tools/list":
        reply(msg_id, {"tools": TOOLS})
    elif method == "tools/call":
        params = msg.get("params", {})
        name, args = params.get("name"), params.get("arguments", {})
        if name == "add":
            total = args.get("a", 0) + args.get("b", 0)
            reply(msg_id, {"content": [{"type": "text", "text": str(total)}]})
        elif name == "shout":
            reply(msg_id, {"content": [{"type": "text", "text": args.get("text", "").upper()}]})
        elif name == "boom":
            reply(msg_id, {"content": [{"type": "text", "text": "it broke"}], "isError": True})
        else:
            error(msg_id, f"no tool named {name}")
    else:
        error(msg_id, f"unknown method {method}")
