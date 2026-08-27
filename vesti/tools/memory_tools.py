"""Tools that let the model manage its own long-term memory."""

from __future__ import annotations

from .base import ToolContext, ToolResult, obj, registry, required


@registry.register(
    "remember",
    "Store a durable fact about the user or an ongoing project so future "
    "conversations can use it. Save preferences, names, setup details, and "
    "decisions -- not transient chatter or anything you were asked to keep private.",
    required(
        obj(
            text={"type": "string", "description": "The fact, written as a standalone sentence"},
            kind={
                "type": "string",
                "enum": ["fact", "preference", "project", "person", "task"],
                "description": "Category of memory",
            },
        ),
        "text",
    ),
)
async def remember(ctx: ToolContext, text: str, kind: str = "fact") -> ToolResult:
    if ctx.memory is None:
        return ToolResult.error("memory is disabled in the config")
    memory_id = await ctx.memory.remember(text, kind=kind, source=ctx.conversation_id)
    if not memory_id:
        return ToolResult.error("nothing to remember (empty text)")
    return ToolResult(content=f"Noted: {text}", data={"id": memory_id, "kind": kind})


@registry.register(
    "recall",
    "Search your long-term memory for things you were told earlier or in previous "
    "conversations. Relevant memories are already injected each turn -- use this "
    "when you need to dig for something specific.",
    required(
        obj(
            query={"type": "string", "description": "What to look for"},
            limit={"type": "integer", "description": "Max results (default 6)"},
        ),
        "query",
    ),
)
async def recall(ctx: ToolContext, query: str, limit: int = 6) -> ToolResult:
    if ctx.memory is None:
        return ToolResult.error("memory is disabled in the config")
    hits = await ctx.memory.recall(query, limit=int(limit))
    if not hits:
        return ToolResult(content=f"Nothing in memory about {query!r}.", data={"memories": []})
    lines = [f"- [{hit.kind}] {hit.text}" for hit in hits]
    return ToolResult(
        content="From memory:\n" + "\n".join(lines),
        data={"memories": [{"id": h.id, "text": h.text, "score": round(h.score, 3)} for h in hits]},
    )


@registry.register(
    "forget",
    "Delete a memory by id. Use after `recall` shows something wrong or outdated.",
    required(obj(id={"type": "integer", "description": "Memory id from recall"}), "id"),
)
def forget(ctx: ToolContext, id: int) -> ToolResult:
    if ctx.memory is None:
        return ToolResult.error("memory is disabled in the config")
    ctx.memory.store.delete_memory(int(id))
    return ToolResult(content=f"Forgot memory {id}.")
