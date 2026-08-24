import json

import httpx
import pytest

from vesti.agent import Agent
from vesti.llm import Chunk, OllamaBackend, ToolCall
from vesti.memory import MemoryManager, Store

FENCE = "```"


class ScriptedBackend:
    """Replays a scripted list of turns so the loop can be tested without a model."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.seen = []

    async def chat(self, messages, model=None, tools=None, **kwargs):
        self.seen.append({"messages": list(messages), "tools": tools})
        for chunk in self.turns.pop(0):
            yield chunk

    async def complete(self, messages, model=None, **kwargs):
        return "A Title"

    async def embed(self, texts, model=None):
        return [[1.0, 0.0] for _ in texts]


@pytest.fixture
def store(settings):
    store = Store(settings.db_path)
    yield store
    store.close()


def build(settings, store, turns):
    backend = ScriptedBackend(turns)
    memory = MemoryManager(store, backend, settings)
    return Agent(settings, backend, store, memory), backend


async def collect(agent, cid, text, **kwargs):
    events = []
    async for event in agent.respond(cid, text, **kwargs):
        events.append(event)
    return events


async def test_plain_answer_streams_tokens(settings, store):
    agent, _ = build(settings, store, [[Chunk(text="Hello "), Chunk(text="world", done=True)]])
    cid = store.create_conversation()
    events = await collect(agent, cid, "hi")

    tokens = "".join(e.text for e in events if e.type == "token")
    assert tokens == "Hello world"
    assert events[-1].type == "done"
    assert store.get_messages(cid)[-1]["content"] == "Hello world"


async def test_native_tool_call_round_trip(settings, store):
    call = ToolCall(name="current_time", arguments={}, id="c1")
    agent, backend = build(
        settings,
        store,
        [
            [Chunk(tool_calls=[call], done=True)],
            [Chunk(text="It is now.", done=True)],
        ],
    )
    cid = store.create_conversation()
    events = await collect(agent, cid, "what time is it")

    kinds = [e.type for e in events]
    assert "tool_start" in kinds and "tool_end" in kinds
    assert [e for e in events if e.type == "tool_end"][0].data["ok"] is True
    assert "It is now." in "".join(e.text for e in events if e.type == "token")

    # The tool result must be fed back into the second request.
    roles = [m["role"] for m in backend.seen[1]["messages"]]
    assert "tool" in roles


async def test_unknown_tool_is_reported_not_raised(settings, store):
    call = ToolCall(name="make_coffee", arguments={}, id="c1")
    agent, _ = build(
        settings,
        store,
        [[Chunk(tool_calls=[call], done=True)], [Chunk(text="Can't.", done=True)]],
    )
    cid = store.create_conversation()
    events = await collect(agent, cid, "coffee")
    end = [e for e in events if e.type == "tool_end"][0]
    assert end.data["ok"] is False
    assert "no tool named" in end.data["preview"]


async def test_disabled_tool_is_refused(settings, store):
    settings.tools.enabled = ["current_time"]
    call = ToolCall(name="shell", arguments={"command": "ls"}, id="c1")
    agent, _ = build(
        settings,
        store,
        [[Chunk(tool_calls=[call], done=True)], [Chunk(text="ok", done=True)]],
    )
    cid = store.create_conversation()
    events = await collect(agent, cid, "list files")
    assert [e for e in events if e.type == "tool_end"][0].data["ok"] is False


async def test_iteration_cap_stops_a_tool_loop(settings, store):
    settings.tools.max_iterations = 3
    call = ToolCall(name="current_time", arguments={}, id="c1")
    agent, _ = build(settings, store, [[Chunk(tool_calls=[call], done=True)]] * 3)
    cid = store.create_conversation()
    events = await collect(agent, cid, "loop forever")
    assert any(e.type == "error" and "tool rounds" in e.text for e in events)


async def test_prompted_protocol_hides_the_fence_from_the_user(settings, store):
    """Models without native tools must not leak raw protocol into the chat."""
    settings.models.chat = "some-old-gguf"          # not in NATIVE_TOOL_HINTS
    block = FENCE + 'tool_call\n{"name": "current_time", "arguments": {}}\n' + FENCE
    agent, _ = build(
        settings,
        store,
        [
            [Chunk(text="Let me check. "), Chunk(text=block, done=True)],
            [Chunk(text="It is now.", done=True)],
        ],
    )
    cid = store.create_conversation()
    events = await collect(agent, cid, "time?")

    streamed = "".join(e.text for e in events if e.type == "token")
    assert "tool_call" not in streamed and FENCE not in streamed
    assert "Let me check." in streamed and "It is now." in streamed
    assert any(e.type == "tool_start" for e in events)


async def test_prompted_protocol_sends_tool_schemas_in_the_prompt(settings, store):
    settings.models.chat = "some-old-gguf"
    agent, backend = build(settings, store, [[Chunk(text="hi", done=True)]])
    cid = store.create_conversation()
    await collect(agent, cid, "hello")

    system = backend.seen[0]["messages"][0]["content"]
    assert "tool_call" in system and "current_time" in system
    assert backend.seen[0]["tools"] is None      # no native schemas for this model


async def test_native_model_gets_schemas_not_prompt_protocol(settings, store):
    settings.models.chat = "qwen2.5:14b-instruct"
    agent, backend = build(settings, store, [[Chunk(text="hi", done=True)]])
    cid = store.create_conversation()
    await collect(agent, cid, "hello")
    assert backend.seen[0]["tools"], "native models should receive tool schemas"


async def test_images_route_to_the_vision_model_without_tools(settings, store):
    settings.models.vision = "llava:7b"
    agent, backend = build(settings, store, [[Chunk(text="A cat.", done=True)]])
    cid = store.create_conversation()
    await collect(agent, cid, "what is this", images=["ZmFrZQ=="])

    assert backend.seen[0]["tools"] is None
    assert store.get_messages(cid)[0]["images"] == ["ZmFrZQ=="]


async def test_memory_is_injected_into_the_system_prompt(settings, store):
    agent, backend = build(settings, store, [[Chunk(text="Sure.", done=True)]])
    await agent.memory.remember("The user is called Sam")
    cid = store.create_conversation()
    await collect(agent, cid, "The user is called Sam")

    assert "The user is called Sam" in backend.seen[0]["messages"][0]["content"]


async def test_backend_error_surfaces_as_an_event(settings, store):
    from vesti.llm import BackendError

    class Broken:
        async def chat(self, *a, **k):
            raise BackendError("ollama is not running")
            yield  # pragma: no cover

        async def embed(self, texts, model=None):
            return []

    agent = Agent(settings, Broken(), store, None)
    cid = store.create_conversation()
    events = await collect(agent, cid, "hi")
    assert any(e.type == "error" and "not running" in e.text for e in events)
    assert events[-1].type == "done"


async def test_conversation_gets_titled(settings, store):
    agent, _ = build(settings, store, [[Chunk(text="Sure.", done=True)]])
    cid = store.create_conversation()
    events = await collect(agent, cid, "hello there")
    assert any(e.type == "title" for e in events)
    assert store.get_title(cid) == "A Title"


# ---- wire protocol -----------------------------------------------------


async def test_ollama_backend_parses_streaming_ndjson(settings):
    """Exercise the real NDJSON parser against a mocked Ollama."""
    frames = [
        {"message": {"content": "Hel"}, "done": False},
        {"message": {"content": "lo"}, "done": False},
        {
            "message": {
                "content": "",
                "tool_calls": [
                    {"function": {"name": "web_search", "arguments": {"query": "x"}}}
                ],
            },
            "done": True,
            "prompt_eval_count": 12,
            "eval_count": 5,
            "total_duration": 2_000_000,
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream"] is True
        body = "\n".join(json.dumps(frame) for frame in frames)
        return httpx.Response(200, text=body)

    backend = OllamaBackend(settings)
    backend._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    chunks = [chunk async for chunk in backend.chat([{"role": "user", "content": "hi"}])]
    assert "".join(c.text for c in chunks) == "Hello"
    assert chunks[-1].tool_calls[0].name == "web_search"
    assert chunks[-1].usage["completion_tokens"] == 5
    await backend.aclose()


async def test_ollama_backend_reports_a_helpful_error(settings):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="model 'nope' not found")

    backend = OllamaBackend(settings)
    backend._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    from vesti.llm import BackendError

    with pytest.raises(BackendError, match="not found"):
        [c async for c in backend.chat([{"role": "user", "content": "hi"}])]
    await backend.aclose()


# ---- hermes / reasoning paths ------------------------------------------


def test_tool_mode_detection(settings, store):
    agent, _ = build(settings, store, [])
    assert agent.tool_mode("hermes-3-llama-3.1:8b") == "hermes"
    assert agent.tool_mode("nous-hermes2:latest") == "hermes"
    assert agent.tool_mode("qwen2.5:14b-instruct") == "native"
    assert agent.tool_mode("some-random-gguf") == "fenced"


async def test_hermes_model_gets_the_xml_tool_block(settings, store):
    settings.models.chat = "hermes3:8b"
    agent, backend = build(settings, store, [[Chunk(text="hi", done=True)]])
    cid = store.create_conversation()
    await collect(agent, cid, "hello")

    system = backend.seen[0]["messages"][0]["content"]
    assert "<tool_call>" in system and "<tools>" in system
    assert backend.seen[0]["tools"] is None      # not native schemas


async def test_hermes_tool_call_is_executed(settings, store):
    settings.models.chat = "hermes3:8b"
    block = '<tool_call>\n{"name": "current_time", "arguments": {}}\n</tool_call>'
    agent, backend = build(
        settings,
        store,
        [
            [Chunk(text="Let me look. "), Chunk(text=block, done=True)],
            [Chunk(text="It is now.", done=True)],
        ],
    )
    cid = store.create_conversation()
    events = await collect(agent, cid, "time?")

    streamed = "".join(e.text for e in events if e.type == "token")
    assert "<tool_call>" not in streamed
    assert any(e.type == "tool_start" and e.text == "current_time" for e in events)
    # The result is fed back in the tag format Hermes expects.
    replayed = backend.seen[1]["messages"]
    assert any("<tool_response>" in str(m.get("content", "")) for m in replayed)


async def test_reasoning_is_streamed_separately_not_as_answer(settings, store):
    agent, _ = build(
        settings,
        store,
        [[Chunk(text="<think>hmm, 6*7</think>"), Chunk(text="It's 42.", done=True)]],
    )
    cid = store.create_conversation()
    events = await collect(agent, cid, "6*7?")

    answer = "".join(e.text for e in events if e.type == "token")
    thinking = "".join(e.text for e in events if e.type == "reasoning")
    assert answer.strip() == "It's 42."
    assert "hmm" in thinking
    assert "<think>" not in answer


async def test_reasoning_is_not_persisted_into_history(settings, store):
    agent, _ = build(
        settings, store, [[Chunk(text="<think>secret</think>Answer.", done=True)]]
    )
    cid = store.create_conversation()
    await collect(agent, cid, "q")
    stored = store.get_messages(cid)[-1]["content"]
    assert stored == "Answer." and "secret" not in stored


async def test_multiple_tool_calls_in_one_turn_all_run(settings, store):
    settings.models.chat = "hermes3:8b"
    block = (
        '<tool_call>{"name": "current_time", "arguments": {}}</tool_call>'
        '<tool_call>{"name": "list_dir", "arguments": {"path": "."}}</tool_call>'
    )
    agent, _ = build(
        settings,
        store,
        [[Chunk(text=block, done=True)], [Chunk(text="Done.", done=True)]],
    )
    cid = store.create_conversation()
    events = await collect(agent, cid, "check things")
    started = [e.text for e in events if e.type == "tool_start"]
    assert started == ["current_time", "list_dir"]
