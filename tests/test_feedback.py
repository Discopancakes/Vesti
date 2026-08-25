"""Citations and the feedback loop."""

import pytest

from vesti.memory import Store
from vesti.router import Router
from vesti.tools import ToolContext, registry

# ---- citations ----------------------------------------------------------


def test_cite_numbers_sources_from_one(settings):
    ctx = ToolContext(settings=settings)
    assert ctx.cite("https://a.io", "A") == 1
    assert ctx.cite("https://b.io", "B") == 2


def test_citing_the_same_url_twice_reuses_the_number(settings):
    ctx = ToolContext(settings=settings)
    assert ctx.cite("https://a.io", "A") == 1
    assert ctx.cite("https://a.io", "A again") == 1
    assert len(ctx.sources) == 1


def test_a_source_without_a_title_falls_back_to_its_url(settings):
    ctx = ToolContext(settings=settings)
    ctx.cite("https://a.io")
    assert ctx.sources[0]["title"] == "https://a.io"


def test_page_title_extraction():
    from vesti.tools.web import _page_title

    assert _page_title("<html><head><title>Hello &amp; hi</title></head>") == "Hello & hi"
    assert _page_title("<html><body>no title</body></html>") == ""


async def test_document_search_cites_its_hits(tmp_path, settings):
    """A cited passage should be traceable back to the file it came from."""
    from vesti.rag import DocumentIndex

    library = tmp_path / "lib"
    library.mkdir()
    (library / "notes.md").write_text("The deploy key lives in the vault.")
    settings.rag.enabled = True
    settings.rag.paths = [str(library)]

    class Embedder:
        async def embed(self, texts, model=None):
            return [[float("deploy" in t.lower())] for t in texts]

    store = Store(settings.db_path)
    try:
        index = DocumentIndex(settings, store, Embedder())
        await index.reindex()

        ctx = ToolContext(settings=settings, documents=index)
        result = await registry.get("search_documents").run(ctx, query="deploy key")
        assert result.ok
        assert ctx.sources and ctx.sources[0]["kind"] == "document"
        assert "[1]" in result.content
    finally:
        store.close()


# ---- feedback storage ---------------------------------------------------


@pytest.fixture
def store(settings):
    store = Store(settings.db_path)
    yield store
    store.close()


def test_feedback_is_stored(store):
    store.add_feedback("up", conversation_id="c1", model="qwen:7b", category="code")
    rows = store.feedback_summary()
    assert rows[0]["rating"] == "up" and rows[0]["model"] == "qwen:7b"


def test_model_scores_aggregate_by_category(store):
    for _ in range(3):
        store.add_feedback("up", model="good:7b", category="code")
    for _ in range(2):
        store.add_feedback("down", model="bad:7b", category="code")
    store.add_feedback("up", model="good:7b", category="research")

    scores = store.model_scores()
    assert scores[("code", "good:7b")] == {"up": 3, "down": 0}
    assert scores[("code", "bad:7b")] == {"up": 0, "down": 2}
    assert scores[("research", "good:7b")]["up"] == 1


def test_feedback_without_a_model_is_not_scored(store):
    store.add_feedback("down", note="just bad")
    assert store.model_scores() == {}


# ---- feedback steering the router --------------------------------------


class FakeBackend:
    def __init__(self, models):
        self.models = models

    async def list_models(self):
        return list(self.models)


LIBRARY = ["qwen2.5-coder:14b", "qwen2.5-coder:7b"]


async def test_routing_is_unchanged_without_feedback(settings, store):
    settings.router.enabled = True
    router = Router(settings, FakeBackend(LIBRARY), store)
    model, category, _ = await router.route("refactor this python function")
    assert category == "code"
    assert model == "qwen2.5-coder:14b"      # the bigger one, on capability


async def test_repeated_downvotes_shift_the_choice(settings, store):
    """If the bigger model keeps disappointing you, stop picking it."""
    settings.router.enabled = True
    for _ in range(5):
        store.add_feedback("down", model="qwen2.5-coder:14b", category="code")
        store.add_feedback("up", model="qwen2.5-coder:7b", category="code")

    router = Router(settings, FakeBackend(LIBRARY), store)
    model, _, _ = await router.route("refactor this python function")
    assert model == "qwen2.5-coder:7b"


async def test_a_single_vote_is_not_enough_to_flip_routing(settings, store):
    settings.router.enabled = True
    store.add_feedback("down", model="qwen2.5-coder:14b", category="code")

    router = Router(settings, FakeBackend(LIBRARY), store)
    model, _, _ = await router.route("refactor this python function")
    assert model == "qwen2.5-coder:14b"


async def test_feedback_in_one_category_does_not_leak_into_another(settings, store):
    settings.router.enabled = True
    for _ in range(5):
        store.add_feedback("down", model="qwen2.5-coder:14b", category="research")

    router = Router(settings, FakeBackend(LIBRARY), store)
    model, _, _ = await router.route("refactor this python function")
    assert model == "qwen2.5-coder:14b"      # code routing is untouched


async def test_a_router_without_a_store_still_works(settings):
    settings.router.enabled = True
    router = Router(settings, FakeBackend(LIBRARY))
    model, _, _ = await router.route("refactor this python function")
    assert model == "qwen2.5-coder:14b"
