"""Context compaction: long conversations must degrade, not lose their start."""

import pytest

from vesti.memory import MemoryManager, Store


class FakeBackend:
    """Summarizes by concatenating; deterministic and offline."""

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.summaries = 0

    async def complete(self, messages, model=None, **kwargs):
        if self.fail:
            raise RuntimeError("model server down")
        self.summaries += 1
        transcript = messages[-1]["content"]
        return f"SUMMARY({transcript.count(chr(10)) + 1} lines)"

    async def embed(self, texts, model=None):
        return [[1.0, 0.0] for _ in texts]


@pytest.fixture
def store(settings):
    store = Store(settings.db_path)
    yield store
    store.close()


def fill(store, cid, count):
    for i in range(count):
        store.add_message(cid, {"role": "user" if i % 2 == 0 else "assistant",
                                "content": f"message {i}"})


async def test_short_conversation_is_left_alone(store, settings):
    settings.memory.compact_after_messages = 40
    manager = MemoryManager(store, FakeBackend(), settings)
    cid = store.create_conversation()
    fill(store, cid, 10)

    assert await manager.maybe_compact(cid) is False
    assert store.get_summary(cid) == ""
    assert store.count_messages(cid, include_compacted=False) == 10


async def test_long_conversation_is_compacted(store, settings):
    settings.memory.compact_after_messages = 20
    manager = MemoryManager(store, FakeBackend(), settings)
    cid = store.create_conversation()
    fill(store, cid, 50)

    assert await manager.maybe_compact(cid, keep=10) is True
    assert store.get_summary(cid).startswith("SUMMARY(")
    # The 10 most recent stay verbatim; the rest are folded away.
    assert store.count_messages(cid, include_compacted=False) == 10
    # Nothing is deleted -- the full transcript still replays in the UI.
    assert store.count_messages(cid) == 50


async def test_recent_messages_are_the_ones_kept(store, settings):
    settings.memory.compact_after_messages = 20
    manager = MemoryManager(store, FakeBackend(), settings)
    cid = store.create_conversation()
    fill(store, cid, 40)
    await manager.maybe_compact(cid, keep=5)

    live = store.get_messages(cid, include_compacted=False)
    assert [m["content"] for m in live] == [f"message {i}" for i in range(35, 40)]


async def test_summary_is_merged_not_replaced_on_second_pass(store, settings):
    settings.memory.compact_after_messages = 20
    backend = FakeBackend()
    manager = MemoryManager(store, backend, settings)
    cid = store.create_conversation()

    fill(store, cid, 40)
    await manager.maybe_compact(cid, keep=5)
    first = store.get_summary(cid)

    fill(store, cid, 40)
    await manager.maybe_compact(cid, keep=5)

    assert backend.summaries == 2
    assert store.get_summary(cid) != first      # it was updated, not left stale
    assert store.count_messages(cid) == 80      # still nothing deleted


async def test_a_failed_summary_keeps_messages_live(store, settings):
    """If the model is down, a long prompt beats amnesia."""
    settings.memory.compact_after_messages = 20
    manager = MemoryManager(store, FakeBackend(fail=True), settings)
    cid = store.create_conversation()
    fill(store, cid, 40)

    assert await manager.maybe_compact(cid, keep=5) is False
    assert store.count_messages(cid, include_compacted=False) == 40
    assert store.get_summary(cid) == ""


async def test_compaction_can_be_disabled(store, settings):
    settings.memory.compact_after_messages = 0
    manager = MemoryManager(store, FakeBackend(), settings)
    cid = store.create_conversation()
    fill(store, cid, 100)
    assert await manager.maybe_compact(cid) is False


def test_migration_adds_columns_to_an_older_database(tmp_path):
    """A database made before compaction existed must still open."""
    import sqlite3

    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.executescript(
        """
        CREATE TABLE conversations (
            id TEXT PRIMARY KEY, title TEXT NOT NULL DEFAULT 'New chat',
            persona TEXT NOT NULL DEFAULT 'grok', created_at REAL NOT NULL,
            updated_at REAL NOT NULL, archived INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT NOT NULL,
            role TEXT NOT NULL, content TEXT NOT NULL DEFAULT '', tool_calls TEXT,
            tool_call_id TEXT, name TEXT, images TEXT, created_at REAL NOT NULL);
        INSERT INTO conversations VALUES ('c1', 'Old chat', 'grok', 1.0, 1.0, 0);
        INSERT INTO messages (conversation_id, role, content, created_at)
            VALUES ('c1', 'user', 'hello from before', 1.0);
        """
    )
    old.commit()
    old.close()

    store = Store(path)
    assert store.get_summary("c1") == ""
    assert store.count_messages("c1", include_compacted=False) == 1
    assert store.get_messages("c1")[0]["content"] == "hello from before"
    store.close()
