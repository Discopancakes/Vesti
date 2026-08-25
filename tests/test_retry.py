"""Retrying transient backend failures."""

import json

import httpx
import pytest

from vesti.llm import BackendError, OllamaBackend, with_retry

# ---- classification -----------------------------------------------------


def test_a_backend_error_is_not_retryable_by_default():
    assert BackendError("boom").retryable is False


def test_retryable_can_be_set():
    assert BackendError("busy", retryable=True).retryable is True


# ---- the helper ---------------------------------------------------------


async def test_with_retry_returns_on_success():
    calls = []

    async def attempt():
        calls.append(1)
        return "ok"

    assert await with_retry(attempt, attempts=3, base_delay=0, what="x") == "ok"
    assert len(calls) == 1


async def test_with_retry_retries_a_transient_failure():
    calls = []

    async def attempt():
        calls.append(1)
        if len(calls) < 3:
            raise BackendError("still loading", retryable=True)
        return "ok"

    assert await with_retry(attempt, attempts=5, base_delay=0, what="x") == "ok"
    assert len(calls) == 3


async def test_with_retry_does_not_retry_a_permanent_failure():
    """Retrying a 404 for a model you never pulled just wastes your time."""
    calls = []

    async def attempt():
        calls.append(1)
        raise BackendError("model not found", retryable=False)

    with pytest.raises(BackendError, match="not found"):
        await with_retry(attempt, attempts=5, base_delay=0, what="x")
    assert len(calls) == 1


async def test_with_retry_gives_up_after_the_limit():
    calls = []

    async def attempt():
        calls.append(1)
        raise BackendError("busy", retryable=True)

    with pytest.raises(BackendError):
        await with_retry(attempt, attempts=3, base_delay=0, what="x")
    assert len(calls) == 3


# ---- through a real backend --------------------------------------------


def ndjson(*frames):
    return "\n".join(json.dumps(frame) for frame in frames)


async def test_chat_retries_a_connection_refused_then_succeeds(settings):
    """Ollama loading a large model into VRAM refuses connections briefly."""
    settings.retry_attempts = 3
    settings.retry_delay = 0
    attempts = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) < 3:
            raise httpx.ConnectError("connection refused")
        return httpx.Response(
            200, text=ndjson({"message": {"content": "hello"}, "done": True})
        )

    backend = OllamaBackend(settings)
    backend._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    chunks = [c async for c in backend.chat([{"role": "user", "content": "hi"}])]
    assert "".join(c.text for c in chunks) == "hello"
    assert len(attempts) == 3
    await backend.aclose()


async def test_chat_retries_a_503(settings):
    settings.retry_attempts = 3
    settings.retry_delay = 0
    attempts = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) == 1:
            return httpx.Response(503, text="server restarting")
        return httpx.Response(200, text=ndjson({"message": {"content": "ok"}, "done": True}))

    backend = OllamaBackend(settings)
    backend._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    chunks = [c async for c in backend.chat([{"role": "user", "content": "hi"}])]
    assert "".join(c.text for c in chunks) == "ok"
    assert len(attempts) == 2
    await backend.aclose()


async def test_chat_does_not_retry_a_404(settings):
    settings.retry_attempts = 3
    settings.retry_delay = 0
    attempts = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        return httpx.Response(404, text="model 'nope' not found")

    backend = OllamaBackend(settings)
    backend._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with pytest.raises(BackendError, match="not found"):
        [c async for c in backend.chat([{"role": "user", "content": "hi"}])]
    assert len(attempts) == 1
    await backend.aclose()


async def test_a_stream_that_started_is_not_replayed(settings):
    """Retrying a partly-delivered stream would duplicate tokens."""
    settings.retry_attempts = 3
    settings.retry_delay = 0
    attempts = []

    class OneShotTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            attempts.append(1)
            return httpx.Response(
                200, content=b'{"message": {"content": "half "}, "done": false}\n'
            )

    backend = OllamaBackend(settings)
    backend._client = httpx.AsyncClient(transport=OneShotTransport())
    chunks = [c async for c in backend.chat([{"role": "user", "content": "hi"}])]

    assert len(attempts) == 1, "a stream that yielded must not be restarted"
    assert "".join(c.text for c in chunks) == "half "
    await backend.aclose()


async def test_embed_retries(settings):
    settings.retry_attempts = 3
    settings.retry_delay = 0
    attempts = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) < 2:
            raise httpx.ConnectError("refused")
        return httpx.Response(200, json={"embeddings": [[1.0, 2.0]]})

    backend = OllamaBackend(settings)
    backend._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert await backend.embed(["hi"]) == [[1.0, 2.0]]
    assert len(attempts) == 2
    await backend.aclose()


async def test_list_models_retries(settings):
    settings.retry_attempts = 2
    settings.retry_delay = 0
    attempts = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) < 2:
            raise httpx.ConnectError("refused")
        return httpx.Response(200, json={"models": [{"name": "qwen2.5:7b"}]})

    backend = OllamaBackend(settings)
    backend._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert await backend.list_models() == ["qwen2.5:7b"]
    await backend.aclose()
