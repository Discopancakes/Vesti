"""Handing a subtask to the model best suited to it.

Routing picks one model per turn, which is the right unit most of the time. But
a request like "read this stack trace, then write the fix, then explain it to
me" has three different shapes in it, and the model that is best at the middle
step is rarely best at the last one.

`delegate` runs a subtask as its own short agent turn, routed independently. It
returns only the result, so the parent's context stays small -- delegating a
long research step costs the parent a paragraph rather than twenty tool calls.
"""

from __future__ import annotations

from .base import ToolContext, ToolResult, obj, registry, required

# Guards against a delegation loop: a sub-agent that delegates that delegates.
MAX_DEPTH = 2


@registry.register(
    "delegate",
    "Hand one self-contained subtask to the model best suited to it, and get "
    "back just the result. Use it when part of the work is a different kind of "
    "job from the rest -- writing code, heavy reasoning, or reading a long "
    "source you don't want in your own context. Give it everything it needs: "
    "it cannot see this conversation.",
    required(
        obj(
            task={
                "type": "string",
                "description": "The complete, self-contained subtask, with all "
                "context it needs to do the job alone",
            },
            kind={
                "type": "string",
                "enum": ["code", "reasoning", "research", "general", "fast"],
                "description": "What sort of work it is, so the right model is chosen",
            },
        ),
        "task",
    ),
)
async def delegate(ctx: ToolContext, task: str, kind: str = "general") -> ToolResult:
    agent = getattr(ctx, "agent", None)
    if agent is None:
        return ToolResult.error("delegation is not available in this context")
    if getattr(ctx, "depth", 0) >= MAX_DEPTH:
        return ToolResult.error(
            "delegation is already nested too deep; do this part yourself"
        )
    task = task.strip()
    if not task:
        return ToolResult.error("give the subtask something to do")

    try:
        result = await agent.run_subtask(task, kind=kind, depth=getattr(ctx, "depth", 0) + 1)
    except Exception as exc:
        return ToolResult.error(f"the subtask failed: {exc}")

    if not result.get("text", "").strip():
        return ToolResult.error("the subtask produced no answer")
    return ToolResult(
        content=result["text"],
        data={
            "model": result.get("model", ""),
            "kind": kind,
            "tools_used": result.get("tools_used", []),
        },
    )
