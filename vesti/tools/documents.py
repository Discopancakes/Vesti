"""Search the user's own indexed documents."""

from __future__ import annotations

from pathlib import Path

from .base import ToolContext, ToolResult, obj, registry, required


@registry.register(
    "search_documents",
    "Search the user's own indexed files -- their notes, documents and code. "
    "Use this before searching the web when the question is about their "
    "projects, their writing, or anything personal to them.",
    required(
        obj(
            query={"type": "string", "description": "What to look for"},
            limit={"type": "integer", "description": "How many passages (default 5)"},
        ),
        "query",
    ),
)
async def search_documents(ctx: ToolContext, query: str, limit: int = 5) -> ToolResult:
    index = getattr(ctx, "documents", None)
    if index is None or not index.enabled:
        return ToolResult.error(
            "document search is off; set rag.enabled = true and list rag.paths in vesti.toml"
        )
    hits = await index.search(query, limit=max(1, min(int(limit), 15)))
    if not hits:
        return ToolResult(content=f"Nothing in your documents about {query!r}.",
                          data={"results": []})

    lines = [f"From your documents, matching {query!r}:"]
    for hit in hits:
        excerpt = hit["text"].strip()
        if len(excerpt) > 900:
            excerpt = excerpt[:900] + "…"
        number = ctx.cite(hit["path"], Path(hit["path"]).name, kind="document")
        lines.append(f"\n[{number}] {hit['path']} (chunk {hit['chunk']})\n{excerpt}")
    return ToolResult(
        content="\n".join(lines),
        data={"results": [{"path": h["path"], "score": round(h["score"], 3)} for h in hits]},
    )
