"""Sub-agent delegation: one subtask, routed on its own merits."""

import pytest

from vesti.agent import Agent
from vesti.llm import Chunk
from vesti.memory import MemoryManager, Store
from vesti.tools import ToolContext, registry


class RoutingBackend:
    """Scripted turns, and a model list so the router has real choices."""

    def __init__(self, turns, models=None):
        self.turns = list(turns)
        self.seen = []
        self.models = models or [
            "llama3.1:8b", "qwen2.5-coder:32b", "deepseek-r1:14b",
        ]

    async def chat(self, messages, model=None, tools=None, **kwargs):
        self.seen.append({"model": model, "messages": list(messages)})
        for chunk in self.turns.pop(0) if self.turns else [Chunk(text="", done=True)]:
            yield chunk

    async def complete(self, messages, model=None, **kwargs):
        return "A Title"

    async def embed(self, texts, model=None):
        return [[1.0, 0.0] for _ in texts]

    async def list_models(self):
        return list(self.models)


@pytest.fixture
def store(settings):
    store = Store(settings.db_path)
    yield store
    store.close()


def build(settings, store, turns):
    settings.router.enabled = True
    settings.tools.enabled = [*settings.tools.enabled, "delegate"]
    backend = RoutingBackend(turns)
    memory = MemoryManager(store, backend, settings)
    return Agent(settings, backend, store, memory), backend


async def test_a_subtask_runs_on_the_model_for_its_kind(settings, store):
    agent, backend = build(settings, store, [[Chunk(text="def f(): pass", done=True)]])
    result = await agent.run_subtask("write a function", kind="code")

    assert result["text"] == "def f(): pass"
    assert result["model"] == "qwen2.5-coder:32b"
    assert backend.seen[0]["model"] == "qwen2.5-coder:32b"


async def test_reasoning_subtasks_get_the_reasoning_model(settings, store):
    agent, _ = build(settings, store, [[Chunk(text="42", done=True)]])
    result = await agent.run_subtask("prove it", kind="reasoning")
    assert result["model"] == "deepseek-r1:14b"


async def test_a_subtask_does_not_pollute_the_conversation_list(settings, store):
    """A research detour should not leave debris in the sidebar."""
    agent, _ = build(settings, store, [[Chunk(text="done", done=True)]])
    before = len(store.list_conversations())

    await agent.run_subtask("go and find out", kind="research")
    assert len(store.list_conversations()) == before


async def test_the_delegate_tool_returns_the_subtask_result(settings, store):
    agent, _ = build(settings, store, [[Chunk(text="the sub answer", done=True)]])
    ctx = ToolContext(settings=settings, agent=agent, depth=0)

    result = await registry.get("delegate").run(ctx, task="do the thing", kind="general")
    assert result.ok and result.content == "the sub answer"
    assert result.data["kind"] == "general"


async def test_delegation_depth_is_capped(settings, store):
    """A sub-agent delegating to a sub-agent must not recurse forever."""
    agent, _ = build(settings, store, [])
    ctx = ToolContext(settings=settings, agent=agent, depth=2)

    result = await registry.get("delegate").run(ctx, task="go deeper")
    assert not result.ok and "too deep" in result.content


async def test_delegate_without_an_agent_is_a_clean_error(settings):
    ctx = ToolContext(settings=settings, agent=None)
    result = await registry.get("delegate").run(ctx, task="anything")
    assert not result.ok and "not available" in result.content


async def test_an_empty_subtask_is_refused(settings, store):
    agent, _ = build(settings, store, [])
    ctx = ToolContext(settings=settings, agent=agent)
    result = await registry.get("delegate").run(ctx, task="   ")
    assert not result.ok


async def test_a_silent_subtask_is_reported_not_returned_blank(settings, store):
    agent, _ = build(settings, store, [[Chunk(text="", done=True)]])
    ctx = ToolContext(settings=settings, agent=agent)
    result = await registry.get("delegate").run(ctx, task="say nothing")
    assert not result.ok and "no answer" in result.content


async def test_a_sub_agent_does_not_plan_or_verify(settings, store):
    """Planning inside a step of someone else's plan is wasted latency."""
    settings.agent.plan = "always"
    settings.agent.verify = True
    agent, _ = build(settings, store, [[Chunk(text="sub result", done=True)]])

    events = []
    async for event in agent.respond(
        store.create_conversation(), "do a multi part job and then another", depth=1
    ):
        events.append(event.type)

    assert "plan" not in events and "verify" not in events


async def test_the_top_level_turn_still_plans(settings, store):
    settings.agent.plan = "always"
    agent, _ = build(settings, store, [[Chunk(text="ok", done=True)]])
    events = []
    async for event in agent.respond(store.create_conversation(), "do it", depth=0):
        events.append(event.type)
    assert "plan" in events
