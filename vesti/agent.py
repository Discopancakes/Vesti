"""The agent loop.

Takes a user turn, streams a reply, and runs tools in between until the model
stops asking for them. Three tool-calling paths, picked per model:

1. **Native** -- the server reports structured tool calls. Preferred when available.
2. **Hermes** -- ``<tool_call>`` XML, which Hermes and most function-calling
   GGUF fine-tunes are actually trained on. More reliable than generic prompting
   for those models.
3. **Fenced** -- a ```tool_call JSON block, for everything else.

Reasoning models (`<think>` blocks) are handled on all three paths: the chain of
thought is streamed as a separate event so the UI can tuck it away instead of
dumping it into the answer.

The loop yields :class:`Event` objects so callers render tokens as they arrive.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from .budget import fit
from .config import Settings
from .llm import BackendError, LLMBackend, ToolCall
from .memory import MemoryManager, Store
from .persona import build_system_prompt, get_persona
from .planner import Planner
from .protocol import StreamFilter, hermes_system_block
from .router import Router
from .tools import ToolContext, registry

# Models that expose native tool calling through Ollama / llama.cpp.
NATIVE_TOOL_HINTS = (
    "qwen2.5", "qwen3", "llama3", "llama-3", "mistral", "mixtral", "firefunction",
    "command-r", "granite", "devstral", "gpt-oss", "magistral", "cogito", "watt",
)
# Models fine-tuned on the Hermes <tool_call> format.
HERMES_HINTS = ("hermes", "openhermes", "nous", "dolphin", "functionary")

FENCED_PROTOCOL = """
You have no native tool-calling channel, so use this text protocol instead.

To call a tool, emit a fenced block and then stop:

```tool_call
{"name": "web_search", "arguments": {"query": "current bitcoin price"}}
```

The result comes back as a tool_result message. You may then call another tool or
answer. Only call tools from the list below. When you have what you need, answer
normally with no fenced block.

Tools:
%s
"""


@dataclass
class Event:
    """Something the agent wants the caller to know about."""

    type: str  # token | reasoning | tool_start | tool_end | usage | error | done | title
    text: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    def to_sse(self) -> str:
        payload: dict[str, Any] = {"type": self.type, "text": self.text}
        if self.data:
            payload["data"] = self.data
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


class Agent:
    def __init__(
        self,
        settings: Settings,
        backend: LLMBackend,
        store: Store,
        memory: MemoryManager | None = None,
        router: Router | None = None,
        planner: Planner | None = None,
        documents: Any = None,
    ):
        self.settings = settings
        self.backend = backend
        self.store = store
        self.memory = memory
        self.router = router or Router(settings, backend)
        self.planner = planner or Planner(settings, backend)
        self.documents = documents

    # ---- capability detection -----------------------------------------

    def tool_mode(self, model: str) -> str:
        """Which tool protocol to use for this model: native, hermes, or fenced."""
        lowered = model.lower()
        if any(hint in lowered for hint in HERMES_HINTS):
            return "hermes"
        if any(hint in lowered for hint in NATIVE_TOOL_HINTS):
            return "native"
        return "fenced"

    # ---- main entry point ---------------------------------------------

    async def respond(
        self,
        conversation_id: str,
        user_text: str,
        *,
        images: list[str] | None = None,
        persona: str | None = None,
        model: str | None = None,
        use_tools: bool = True,
        depth: int = 0,
    ) -> AsyncIterator[Event]:
        """Run one full turn, streaming events as they happen."""
        persona_obj = get_persona(persona or self.settings.persona)

        # An explicit model from the caller always wins; otherwise route the
        # request to whichever installed model is strongest at this kind of task.
        category, why = "", ""
        if model:
            why = "chosen by you"
        else:
            model, category, why = await self.router.route(user_text, has_images=bool(images))
        if self.settings.router.explain:
            yield Event("model", model, data={"category": category, "why": why})

        user_message: dict[str, Any] = {"role": "user", "content": user_text}
        if images:
            user_message["images"] = images
        self.store.add_message(conversation_id, user_message)

        tools = registry.enabled(self.settings) if use_tools else []
        # Vision models generally can't handle tools and an image in one request.
        if images:
            tools = []
        mode = self.tool_mode(model) if tools else "none"

        memory_block = ""
        summary = ""
        if self.memory is not None and self.memory.enabled:
            try:
                memory_block = await self.memory.context_block(user_text)
            except Exception:
                memory_block = ""  # recall is a bonus, never a blocker
            try:
                # Fold older turns into a summary before building the prompt,
                # so a long conversation loses detail gracefully instead of
                # losing its beginning outright when the window slides.
                await self.memory.maybe_compact(conversation_id)
                summary = self.store.get_summary(conversation_id)
            except Exception:
                summary = ""

        extra = ""
        if mode == "hermes":
            extra = hermes_system_block([tool.schema()["function"] for tool in tools])
        elif mode == "fenced":
            extra = FENCED_PROTOCOL % "\n".join(
                f"- {tool.name}: {tool.description}\n  arguments: "
                f"{json.dumps(tool.parameters.get('properties', {}))}"
                for tool in tools
            )

        plan = None
        if depth == 0 and tools and self.planner.should_plan(
            user_text, has_images=bool(images)
        ):
            plan = await self.planner.plan(user_text, model=model)
            if plan:
                yield Event("plan", "\n".join(plan.steps), data={"steps": plan.steps})
                extra = plan.as_prompt() + ("\n\n" + extra if extra else "")

        if tools:
            extra = (
                "When a tool result is numbered like [1], cite it inline with that "
                "same number wherever you use the fact it gave you. Never invent a "
                "citation number, and never cite something you did not actually read."
                + ("\n\n" + extra if extra else "")
            )

        if summary:
            extra = (
                "Earlier in this conversation (summarized):\n"
                f"{summary}\n"
                "Continue naturally; do not mention that a summary exists."
                + ("\n\n" + extra if extra else "")
            )

        system_prompt = build_system_prompt(
            persona_obj,
            memory_block=memory_block,
            tool_names=[tool.name for tool in tools] if mode == "native" else None,
            extra=extra,
        )

        ctx = ToolContext(
            settings=self.settings,
            conversation_id=conversation_id,
            memory=self.memory,
            backend=self.backend,
            documents=self.documents,
            agent=self,
            depth=depth,
        )
        schemas = [tool.schema() for tool in tools] if mode == "native" else None
        history = self.store.get_messages(
            conversation_id, limit=60, include_compacted=False
        )
        messages = [{"role": "system", "content": system_prompt}, *history]

        used: list[str] = []
        answer = ""
        failed = False
        try:
            async for event in self._loop(
                messages, conversation_id, ctx, schemas, model, persona_obj, mode
            ):
                if event.type == "tool_start":
                    used.append(event.text)
                elif event.type == "token":
                    answer += event.text
                elif event.type == "error":
                    failed = True
                yield event

            # Verification: a local model will happily declare success on work
            # it only half did, so check the answer against the request before
            # letting it stand.
            rounds = 0
            while (
                depth == 0  # a sub-agent's work is checked by its caller
                and self.settings.agent.verify
                and not failed  # a turn that already errored is not worth re-checking
                and (plan or used)
                and rounds < self.settings.agent.max_verify_rounds
            ):
                verdict = await self.planner.verify(
                    user_text, answer, tools_used=used, model=model
                )
                if verdict.ok:
                    break
                rounds += 1
                yield Event("verify", verdict.missing, data={"round": rounds})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "A reviewer checked your answer against the original "
                            f"request and found: {verdict.missing}\n\n"
                            "Fix it now. Use your tools if you need to. Reply with the "
                            "corrected full answer only -- do not mention this note."
                        ),
                    }
                )
                answer = ""
                async for event in self._loop(
                    messages, conversation_id, ctx, schemas, model, persona_obj, mode
                ):
                    if event.type == "tool_start":
                        used.append(event.text)
                    elif event.type == "token":
                        answer += event.text
                    elif event.type == "error":
                        failed = True
                    yield event
        except BackendError as exc:
            yield Event("error", str(exc))
            yield Event("done")
            return

        if self.store.get_title(conversation_id) == "New chat":
            title = await self._make_title(user_text)
            if title:
                self.store.rename_conversation(conversation_id, title)
                yield Event("title", title)
        if ctx.sources:
            yield Event("sources", "", data={"sources": ctx.sources})
        yield Event("done")

    async def _loop(
        self,
        messages: list[dict[str, Any]],
        conversation_id: str,
        ctx: ToolContext,
        schemas: list[dict[str, Any]] | None,
        model: str,
        persona: Any,
        mode: str,
    ) -> AsyncIterator[Event]:
        for _ in range(self.settings.tools.max_iterations):
            stream = StreamFilter()
            native_calls: list[ToolCall] = []

            # Tool results accumulate across iterations, so fit the prompt
            # before every request rather than once per turn.
            sending, report = fit(
                messages,
                num_ctx=self.settings.sampling.num_ctx,
                reserve_output=self.settings.sampling.max_tokens,
            )
            if report.changed:
                yield Event(
                    "trimmed",
                    "trimmed to fit the context window",
                    data={
                        "tools_shortened": report.trimmed_tools,
                        "messages_dropped": report.dropped_messages,
                        "tokens_before": report.before,
                        "tokens_after": report.after,
                    },
                )

            async for chunk in self.backend.chat(
                sending, model=model, tools=schemas, temperature=persona.temperature
            ):
                if chunk.text:
                    # Every path runs through the filter: even native-tool models
                    # emit <think> blocks that must not reach the answer.
                    visible, reasoning = stream.feed(chunk.text)
                    if reasoning:
                        yield Event("reasoning", reasoning)
                    if visible:
                        yield Event("token", visible)
                if chunk.tool_calls:
                    native_calls.extend(chunk.tool_calls)
                if chunk.done and chunk.usage:
                    yield Event("usage", data={k: v for k, v in chunk.usage.items() if v})

            parsed = stream.finish()
            # Flush anything the filter was still holding when the stream ended.
            tail = stream.tail(parsed)
            if tail:
                yield Event("token", tail)

            calls = native_calls or [
                ToolCall(name=call["name"], arguments=call["arguments"], id=f"call_{index}")
                for index, call in enumerate(parsed.calls)
            ]

            assistant: dict[str, Any] = {"role": "assistant", "content": parsed.text}
            if not calls:
                messages.append(assistant)
                self.store.add_message(conversation_id, assistant)
                return

            if native_calls:
                assistant["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": call.arguments},
                    }
                    for call in calls
                ]
            else:
                # Replay the model's own syntax so it sees a consistent history.
                assistant["content"] = _replay(parsed.text, calls, mode)
            messages.append(assistant)
            self.store.add_message(conversation_id, assistant)

            # Fan the calls out concurrently -- three searches should take as
            # long as the slowest, not the sum. Results are consumed in the
            # model's original order so the transcript stays deterministic.
            for call in calls:
                yield Event("tool_start", call.name, data={"arguments": call.arguments})
            running = [asyncio.create_task(self._run_tool(call, ctx)) for call in calls]
            try:
                results = await asyncio.gather(*running)
            except asyncio.CancelledError:
                for task in running:
                    task.cancel()
                raise

            for call, result in zip(calls, results):
                yield Event(
                    "tool_end",
                    call.name,
                    data={"ok": result.ok, "preview": result.content[:600], **result.data},
                )
                if native_calls:
                    tool_message: dict[str, Any] = {
                        "role": "tool",
                        "name": call.name,
                        "content": result.content,
                        "tool_call_id": call.id or call.name,
                    }
                elif mode == "hermes":
                    tool_message = {
                        "role": "user",
                        "content": f"<tool_response>\n{result.content}\n</tool_response>",
                    }
                else:
                    tool_message = {
                        "role": "user",
                        "content": f"tool_result for {call.name}:\n{result.content}",
                    }
                messages.append(tool_message)
                self.store.add_message(conversation_id, tool_message)

        yield Event(
            "error",
            f"Stopped after {self.settings.tools.max_iterations} tool rounds without "
            "reaching an answer. Raise tools.max_iterations if that was real work.",
        )

    async def run_subtask(
        self, task: str, *, kind: str = "general", depth: int = 1
    ) -> dict[str, Any]:
        """Run one self-contained subtask on the model best suited to it.

        Deliberately not part of the parent conversation: the sub-agent gets a
        fresh scratch conversation, so a long research detour costs the parent
        only the paragraph it returns. The scratch conversation is deleted
        afterwards rather than cluttering the sidebar.
        """
        await self.router.ready()
        model = self.router.pick(kind) or self.settings.models.chat
        conversation_id = self.store.create_conversation(
            title=f"subtask: {task[:50]}", persona=self.settings.persona
        )
        text: list[str] = []
        used: list[str] = []
        try:
            async for event in self.respond(
                conversation_id,
                task,
                model=model,
                # A sub-agent does not plan or self-verify: it is already one
                # step of someone else's plan, and the parent checks the result.
                persona="assistant",
                depth=depth,
            ):
                if event.type == "token":
                    text.append(event.text)
                elif event.type == "tool_start":
                    used.append(event.text)
        finally:
            self.store.delete_conversation(conversation_id)
        return {"text": "".join(text).strip(), "model": model, "tools_used": used}

    async def _run_tool(self, call: ToolCall, ctx: ToolContext) -> Any:
        from .tools.base import ToolResult

        enabled = {tool.name for tool in registry.enabled(self.settings)}
        tool = registry.get(call.name)
        if tool is None:
            return ToolResult.error(
                f"no tool named {call.name!r}. Available: {', '.join(sorted(enabled))}"
            )
        if call.name not in enabled:
            return ToolResult.error(f"the {call.name!r} tool is disabled in this config")
        return await tool.run(ctx, **call.arguments)

    async def _make_title(self, user_text: str) -> str:
        """A short title from the fast model. Never fatal if it fails."""
        try:
            raw = await asyncio.wait_for(
                self.backend.complete(
                    [
                        {
                            "role": "system",
                            "content": "Reply with a title of at most six words for a "
                            "conversation opening with this message. No quotes, no "
                            "trailing punctuation, no preamble.",
                        },
                        {"role": "user", "content": user_text[:500]},
                    ],
                    model=self.settings.models.fast,
                    temperature=0.3,
                    max_tokens=24,
                ),
                timeout=25,
            )
        except Exception:  # a missing fast model must not break the turn
            return ""
        from .protocol import parse_response

        title = parse_response(raw).text.strip().strip('"').split("\n")[0]
        return title[:120]


def _replay(text: str, calls: list[ToolCall], mode: str) -> str:
    """Rebuild the assistant turn in the syntax the model itself used."""
    rendered = []
    for call in calls:
        payload = json.dumps({"name": call.name, "arguments": call.arguments})
        if mode == "hermes":
            rendered.append(f"<tool_call>\n{payload}\n</tool_call>")
        else:
            rendered.append(f"```tool_call\n{payload}\n```")
    return "\n".join([text, *rendered]).strip()
