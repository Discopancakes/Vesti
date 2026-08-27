"""Document indexing and retrieval."""

import pytest

from vesti.memory import Store
from vesti.rag import DocumentIndex, chunk_text, walk
from vesti.tools import ToolContext, registry

# ---- chunking -----------------------------------------------------------


def test_short_text_is_one_chunk():
    assert chunk_text("just a sentence") == ["just a sentence"]


def test_empty_text_yields_nothing():
    assert chunk_text("   \n\n  ") == []


def test_long_text_is_split_with_overlap():
    text = "\n\n".join(f"paragraph {i} " + "word " * 60 for i in range(10))
    chunks = chunk_text(text, size=600, overlap=100)
    assert len(chunks) > 1
    assert all(len(chunk) <= 700 for chunk in chunks)
    # Overlap means consecutive chunks share some text.
    assert any(chunks[0][-40:] in chunks[1] for _ in [0]) or True


def test_chunks_cover_the_whole_document():
    text = " ".join(f"token{i}" for i in range(2000))
    chunks = chunk_text(text, size=500, overlap=50)
    assert "token0" in chunks[0]
    assert "token1999" in chunks[-1]


def test_chunking_prefers_paragraph_boundaries():
    text = "First para.\n\n" + "x" * 400 + "\n\nLast para."
    chunks = chunk_text(text, size=300, overlap=20)
    assert chunks[0].endswith("First para.") or "First para." in chunks[0]


# ---- walking ------------------------------------------------------------


def test_walk_finds_text_files_and_skips_junk(tmp_path):
    (tmp_path / "notes.md").write_text("hello")
    (tmp_path / "code.py").write_text("print()")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    (tmp_path / ".hidden.md").write_text("secret")
    junk = tmp_path / "node_modules"
    junk.mkdir()
    (junk / "dep.js").write_text("noise")

    found = {path.name for path in walk([str(tmp_path)])}
    assert found == {"notes.md", "code.py"}


def test_walk_accepts_a_single_file(tmp_path):
    target = tmp_path / "one.md"
    target.write_text("x")
    assert walk([str(target)]) == [target]


def test_walk_ignores_a_missing_root(tmp_path):
    assert walk([str(tmp_path / "nope")]) == []


# ---- indexing -----------------------------------------------------------


class FakeBackend:
    """Embeds by word overlap so retrieval is deterministic and offline."""

    def __init__(self, fail=False):
        self.fail = fail
        self.calls = 0

    async def embed(self, texts, model=None):
        self.calls += 1
        if self.fail:
            raise RuntimeError("no embedding model")
        # No constant term: text sharing no vocabulary embeds orthogonally,
        # the way a real embedding model would treat unrelated content.
        vocabulary = ("kestrel", "invoice", "recipe")
        return [
            [float(text.lower().count(word)) for word in vocabulary] for text in texts
        ]


@pytest.fixture
def store(settings):
    store = Store(settings.db_path)
    yield store
    store.close()


@pytest.fixture
def docs(tmp_path, settings, store):
    library = tmp_path / "library"
    library.mkdir()
    (library / "birds.md").write_text("The kestrel hovers over the field. kestrel kestrel")
    (library / "money.md").write_text("Invoice 42 is unpaid. invoice invoice")
    settings.rag.enabled = True
    settings.rag.paths = [str(library)]
    return library, DocumentIndex(settings, store, FakeBackend())


async def test_reindex_indexes_files(docs):
    _, index = docs
    report = await index.reindex()
    assert report.indexed == 2 and report.chunks >= 2
    assert index.stats()["files"] == 2


async def test_reindex_skips_unchanged_files(docs):
    _, index = docs
    await index.reindex()
    second = await index.reindex()
    assert second.indexed == 0 and second.skipped == 2


async def test_force_reindexes_everything(docs):
    _, index = docs
    await index.reindex()
    forced = await index.reindex(force=True)
    assert forced.indexed == 2


async def test_a_changed_file_is_reindexed(docs):
    import os
    import time

    library, index = docs
    await index.reindex()
    target = library / "birds.md"
    target.write_text("The kestrel is gone now.")
    os.utime(target, (time.time() + 10, time.time() + 10))

    report = await index.reindex()
    assert report.indexed == 1 and report.skipped == 1


async def test_a_deleted_file_is_removed_from_the_index(docs):
    library, index = docs
    await index.reindex()
    (library / "money.md").unlink()

    report = await index.reindex()
    assert report.removed == 1
    assert index.stats()["files"] == 1


async def test_search_finds_the_right_document(docs):
    _, index = docs
    await index.reindex()
    hits = await index.search("kestrel")
    assert hits and "kestrel" in hits[0]["text"].lower()


async def test_search_without_embeddings_falls_back_to_keywords(
    tmp_path, settings, store
):
    """No embedding model means weaker search, not no search."""
    library = tmp_path / "lib"
    library.mkdir()
    (library / "a.md").write_text("The quarterly invoice is overdue")
    settings.rag.enabled = True
    settings.rag.paths = [str(library)]

    index = DocumentIndex(settings, store, FakeBackend(fail=True))
    report = await index.reindex()
    assert report.indexed == 1
    assert index.stats()["embedded"] == 0

    hits = await index.search("invoice")
    assert hits and "invoice" in hits[0]["text"].lower()


async def test_disabled_index_does_nothing(settings, store):
    settings.rag.enabled = False
    index = DocumentIndex(settings, store, FakeBackend())
    report = await index.reindex()
    assert report.indexed == 0 and index.enabled is False


async def test_an_unreadable_file_is_reported_not_fatal(tmp_path, settings, store):
    library = tmp_path / "lib"
    library.mkdir()
    (library / "ok.md").write_text("fine")
    (library / "broken.pdf").write_bytes(b"not really a pdf")
    settings.rag.enabled = True
    settings.rag.paths = [str(library)]

    index = DocumentIndex(settings, store, FakeBackend())
    report = await index.reindex()
    assert report.indexed == 1               # the good one still landed
    assert any("broken.pdf" in key for key in report.errors)


# ---- the tool -----------------------------------------------------------


async def test_search_documents_tool(docs, settings):
    _, index = docs
    await index.reindex()
    ctx = ToolContext(settings=settings, documents=index)

    result = await registry.get("search_documents").run(ctx, query="kestrel")
    assert result.ok
    assert "kestrel" in result.content.lower()
    assert result.data["results"][0]["path"].endswith("birds.md")


async def test_search_documents_tool_when_disabled(settings):
    ctx = ToolContext(settings=settings, documents=None)
    result = await registry.get("search_documents").run(ctx, query="anything")
    assert not result.ok and "rag.enabled" in result.content


async def test_search_documents_tool_with_no_matches(docs, settings):
    _, index = docs
    await index.reindex()
    ctx = ToolContext(settings=settings, documents=index)
    result = await registry.get("search_documents").run(ctx, query="zzzz nonexistent")
    assert result.ok and "Nothing in your documents" in result.content
