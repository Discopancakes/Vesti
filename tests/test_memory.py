import pytest

from vesti.memory import MemoryManager, Store


@pytest.fixture
def store(settings):
    store = Store(settings.db_path)
    yield store
    store.close()


def test_conversation_lifecycle(store):
    cid = store.create_conversation(title="Chat one")
    store.add_message(cid, {"role": "user", "content": "hello"})
    store.add_message(cid, {"role": "assistant", "content": "hi"})

    messages = store.get_messages(cid)
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert store.count_messages(cid) == 2
    assert store.list_conversations()[0]["messages"] == 2


def test_tool_calls_survive_a_roundtrip(store):
    cid = store.create_conversation()
    store.add_message(
        cid,
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "function": {"name": "web_search",
                                                     "arguments": {"query": "x"}}}],
        },
    )
    store.add_message(cid, {"role": "tool", "name": "web_search",
                            "content": "results", "tool_call_id": "c1"})
    messages = store.get_messages(cid)
    assert messages[0]["tool_calls"][0]["function"]["name"] == "web_search"
    assert messages[1]["tool_call_id"] == "c1"


def test_get_messages_limit_keeps_chronological_order(store):
    cid = store.create_conversation()
    for i in range(10):
        store.add_message(cid, {"role": "user", "content": f"msg {i}"})
    recent = store.get_messages(cid, limit=3)
    assert [m["content"] for m in recent] == ["msg 7", "msg 8", "msg 9"]


def test_ensure_conversation_honours_client_id(store):
    assert store.ensure_conversation("custom-id") == "custom-id"
    assert store.ensure_conversation("custom-id") == "custom-id"
    generated = store.ensure_conversation(None)
    assert generated and generated != "custom-id"


def test_delete_conversation_cascades(store):
    cid = store.create_conversation()
    store.add_message(cid, {"role": "user", "content": "x"})
    store.delete_conversation(cid)
    assert store.get_messages(cid) == []


def test_duplicate_memories_are_not_stored_twice(store):
    first = store.add_memory("The user runs Arch Linux")
    second = store.add_memory("The user runs Arch Linux")
    assert first == second
    assert len(store.all_memories()) == 1


def test_vector_search_ranks_by_similarity(store):
    store.add_memory("cats are small", embedding=[1.0, 0.0, 0.0])
    store.add_memory("dogs are loud", embedding=[0.0, 1.0, 0.0])
    store.add_memory("kittens are tiny", embedding=[0.9, 0.1, 0.0])

    hits = store.search_memories_vector([1.0, 0.0, 0.0], limit=2)
    assert [h.text for h in hits] == ["cats are small", "kittens are tiny"]
    assert hits[0].score > hits[1].score


def test_vector_search_applies_similarity_floor(store):
    store.add_memory("unrelated", embedding=[0.0, 1.0, 0.0])
    assert store.search_memories_vector([1.0, 0.0, 0.0], min_similarity=0.5) == []


def test_vector_search_skips_stale_dimensions(store):
    """A changed embedding model must not crash recall on old rows."""
    store.add_memory("old model", embedding=[1.0, 0.0])
    store.add_memory("new model", embedding=[1.0, 0.0, 0.0])
    hits = store.search_memories_vector([1.0, 0.0, 0.0])
    assert [h.text for h in hits] == ["new model"]


def test_keyword_search_when_no_embeddings(store):
    store.add_memory("The user's dog is called Biscuit")
    store.add_memory("Something entirely different")
    hits = store.search_memories_text("Biscuit")
    assert hits and "Biscuit" in hits[0].text


def test_stats(store):
    store.add_memory("a", embedding=[1.0])
    store.add_memory("b")
    stats = store.stats()
    assert stats["memories"] == 2 and stats["embedded"] == 1


class FakeBackend:
    """Deterministic stand-in for a local embedding model."""

    def __init__(self, fail=False):
        self.fail = fail
        self.calls = 0

    async def embed(self, texts, model=None):
        self.calls += 1
        if self.fail:
            raise RuntimeError("no embedding model pulled")
        return [[float(len(t)), 1.0, 0.0] for t in texts]


async def test_manager_remembers_and_recalls(store, settings):
    manager = MemoryManager(store, FakeBackend(), settings)
    await manager.remember("The user prefers dark mode", kind="preference")
    hits = await manager.recall("The user prefers dark mode")
    assert hits and hits[0].text == "The user prefers dark mode"


async def test_manager_degrades_without_embeddings(store, settings):
    """No embedding model must mean weaker recall, not a broken assistant."""
    backend = FakeBackend(fail=True)
    manager = MemoryManager(store, backend, settings)
    memory_id = await manager.remember("The user's cat is called Pixel")
    assert memory_id > 0

    hits = await manager.recall("Pixel")
    assert hits and "Pixel" in hits[0].text
    # It stops hammering a backend it already knows is unavailable.
    assert backend.calls == 1


async def test_backfill_embeds_rows_stored_while_offline(store, settings):
    manager = MemoryManager(store, FakeBackend(fail=True), settings)
    await manager.remember("stored while the embed model was missing")
    assert store.stats()["embedded"] == 0

    manager.backend = FakeBackend()
    assert await manager.backfill_embeddings() == 1
    assert store.stats()["embedded"] == 1


async def test_context_block_is_empty_without_matches(store, settings):
    manager = MemoryManager(store, FakeBackend(), settings)
    assert await manager.context_block("anything at all") == ""


async def test_context_block_formats_hits(store, settings):
    manager = MemoryManager(store, FakeBackend(), settings)
    await manager.remember("The user is called Sam")
    block = await manager.context_block("The user is called Sam")
    assert "The user is called Sam" in block
