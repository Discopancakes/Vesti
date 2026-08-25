"""Local model backends.

Two implementations behind one interface:

* :class:`OllamaBackend`  -- the Ollama daemon's native API (`/api/chat`).
* :class:`OpenAIBackend`  -- any OpenAI-compatible server: llama.cpp's
  `--server`, LM Studio, vLLM, text-generation-inference, or Ollama's own
  `/v1` shim.

Both stream deltas and both surface native tool calls when the model supports
them. Nothing here talks to a remote provider; the base URLs are yours.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass, field
from typing import Any

import httpx

from .config import Settings

log = logging.getLogger("vesti.llm")


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": self.arguments}


@dataclass
class Chunk:
    """One streamed piece of a model response."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    done: bool = False
    # Populated on the final chunk when the backend reports them.
    usage: dict[str, Any] = field(default_factory=dict)


class BackendError(RuntimeError):
    """Raised when the local model server is unreachable or unhappy.

    `retryable` marks the failures worth trying again: a connection refused
    while Ollama loads a 40GB model into VRAM, or a 503 mid-restart. A 404 for
    a model you never pulled is not one of those, and retrying it just makes
    you wait three times as long for the same error.
    """

    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


# Status codes worth a second attempt: the server is there but not ready.
RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}


async def with_retry(attempt, *, attempts: int, base_delay: float, what: str):
    """Run `attempt()` with bounded exponential backoff on transient failures."""
    delay = base_delay
    last: BackendError | None = None
    for number in range(1, max(1, attempts) + 1):
        try:
            return await attempt()
        except BackendError as exc:
            if not exc.retryable or number >= attempts:
                raise
            last = exc
            log.info(
                "%s failed (attempt %d/%d): %s -- retrying in %.1fs",
                what, number, attempts, exc, delay,
            )
            await asyncio.sleep(delay)
            delay *= 2
    if last:
        raise last
    raise BackendError(f"{what} failed")


class LLMBackend:
    """Interface implemented by every backend."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._client: httpx.AsyncClient | None = None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self.settings.request_timeout)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    async def _chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        **overrides: Any,
    ) -> AsyncIterator[Chunk]:
        raise NotImplementedError

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        **overrides: Any,
    ) -> AsyncIterator[Chunk]:
        """Stream a reply, retrying transient failures.

        A stream can only be retried before it has yielded anything: once the
        caller has seen tokens, replaying would duplicate them. So a mid-stream
        failure is raised, and only a failure to get started is retried.
        """
        attempts = max(1, self.settings.retry_attempts)
        delay = self.settings.retry_delay
        for number in range(1, attempts + 1):
            started = False
            try:
                async for chunk in self._chat(
                    messages, model=model, tools=tools, **overrides
                ):
                    started = True
                    yield chunk
                return
            except BackendError as exc:
                if started or not exc.retryable or number >= attempts:
                    raise
                log.info(
                    "chat failed before streaming (attempt %d/%d): %s -- retrying in %.1fs",
                    number, attempts, exc, delay,
                )
                await asyncio.sleep(delay)
                delay *= 2

    async def embed(self, texts: Iterable[str], *, model: str | None = None) -> list[list[float]]:
        return await with_retry(
            lambda: self._embed(texts, model=model),
            attempts=self.settings.retry_attempts,
            base_delay=self.settings.retry_delay,
            what="embedding",
        )

    async def _embed(self, texts: Iterable[str], *, model: str | None = None) -> list[list[float]]:
        raise NotImplementedError

    async def list_models(self) -> list[str]:
        return await with_retry(
            self._list_models,
            attempts=self.settings.retry_attempts,
            base_delay=self.settings.retry_delay,
            what="listing models",
        )

    async def _list_models(self) -> list[str]:
        raise NotImplementedError

    async def health(self) -> dict[str, Any]:
        raise NotImplementedError

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        **overrides: Any,
    ) -> str:
        """Non-streaming convenience wrapper used for titles, summaries, routing."""
        parts: list[str] = []
        async for chunk in self.chat(messages, model=model, **overrides):
            parts.append(chunk.text)
        return "".join(parts).strip()


def _sampling(settings: Settings, overrides: dict[str, Any]) -> dict[str, Any]:
    base = settings.sampling.model_dump()
    base.update({k: v for k, v in overrides.items() if v is not None})
    return base


class OllamaBackend(LLMBackend):
    """Ollama's native API. Best default: it handles model loading for you."""

    async def _chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        **overrides: Any,
    ) -> AsyncIterator[Chunk]:
        params = _sampling(self.settings, overrides)
        payload: dict[str, Any] = {
            "model": model or self.settings.models.chat,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": params["temperature"],
                "top_p": params["top_p"],
                "top_k": params["top_k"],
                "repeat_penalty": params["repeat_penalty"],
                "num_ctx": params["num_ctx"],
                "num_predict": params["max_tokens"],
            },
        }
        if params.get("stop"):
            payload["options"]["stop"] = params["stop"]
        if tools:
            payload["tools"] = tools

        url = f"{self.settings.ollama_url.rstrip('/')}/api/chat"
        try:
            async with self.client.stream("POST", url, json=payload) as response:
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", "replace")
                    raise BackendError(
                        f"Ollama returned {response.status_code}: {body[:500]}",
                        retryable=response.status_code in RETRYABLE_STATUS,
                    )
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    message = event.get("message") or {}
                    calls = [
                        ToolCall(
                            name=(call.get("function") or {}).get("name", ""),
                            arguments=_as_dict((call.get("function") or {}).get("arguments")),
                            id=call.get("id") or f"call_{index}",
                        )
                        for index, call in enumerate(message.get("tool_calls") or [])
                    ]
                    if event.get("done"):
                        yield Chunk(
                            text=message.get("content", ""),
                            tool_calls=calls,
                            done=True,
                            usage={
                                "prompt_tokens": event.get("prompt_eval_count"),
                                "completion_tokens": event.get("eval_count"),
                                "total_duration_ms": _ns_to_ms(event.get("total_duration")),
                            },
                        )
                    elif message.get("content") or calls:
                        yield Chunk(text=message.get("content", ""), tool_calls=calls)
        except httpx.HTTPError as exc:
            raise BackendError(
                f"Cannot reach Ollama at {self.settings.ollama_url}. "
                f"Is `ollama serve` running? ({exc})",
                retryable=True,
            ) from exc

    async def _embed(self, texts: Iterable[str], *, model: str | None = None) -> list[list[float]]:
        url = f"{self.settings.ollama_url.rstrip('/')}/api/embed"
        payload = {"model": model or self.settings.models.embed, "input": list(texts)}
        try:
            response = await self.client.post(url, json=payload)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise BackendError(f"Embedding request failed: {exc}", retryable=True) from exc
        return response.json().get("embeddings", [])

    async def _list_models(self) -> list[str]:
        url = f"{self.settings.ollama_url.rstrip('/')}/api/tags"
        try:
            response = await self.client.get(url)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise BackendError(f"Cannot list models: {exc}", retryable=True) from exc
        return sorted(item["name"] for item in response.json().get("models", []))

    async def health(self) -> dict[str, Any]:
        try:
            models = await self.list_models()
            return {"ok": True, "backend": "ollama", "url": self.settings.ollama_url,
                    "models": models}
        except BackendError as exc:
            return {"ok": False, "backend": "ollama", "url": self.settings.ollama_url,
                    "error": str(exc)}


class OpenAIBackend(LLMBackend):
    """OpenAI-compatible servers: llama.cpp, LM Studio, vLLM, TGI."""

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.settings.openai_api_key}"}

    async def _chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        **overrides: Any,
    ) -> AsyncIterator[Chunk]:
        params = _sampling(self.settings, overrides)
        payload: dict[str, Any] = {
            "model": model or self.settings.models.chat,
            "messages": _openai_messages(messages),
            "stream": True,
            "temperature": params["temperature"],
            "top_p": params["top_p"],
            "max_tokens": params["max_tokens"],
        }
        if params.get("stop"):
            payload["stop"] = params["stop"]
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        url = f"{self.settings.openai_base_url.rstrip('/')}/chat/completions"
        # Tool calls arrive as fragments keyed by index; assemble them as we go.
        pending: dict[int, dict[str, str]] = {}
        try:
            async with self.client.stream(
                "POST", url, json=payload, headers=self._headers()
            ) as response:
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", "replace")
                    raise BackendError(
                        f"Server returned {response.status_code}: {body[:500]}",
                        retryable=response.status_code in RETRYABLE_STATUS,
                    )
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        yield Chunk(tool_calls=_finish_tool_calls(pending), done=True)
                        return
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    for choice in event.get("choices", []):
                        delta = choice.get("delta") or {}
                        for fragment in delta.get("tool_calls") or []:
                            slot = pending.setdefault(
                                fragment.get("index", 0), {"id": "", "name": "", "arguments": ""}
                            )
                            if fragment.get("id"):
                                slot["id"] = fragment["id"]
                            function = fragment.get("function") or {}
                            if function.get("name"):
                                slot["name"] += function["name"]
                            if function.get("arguments"):
                                slot["arguments"] += function["arguments"]
                        if delta.get("content"):
                            yield Chunk(text=delta["content"])
                        if choice.get("finish_reason"):
                            yield Chunk(tool_calls=_finish_tool_calls(pending), done=True)
                            return
            yield Chunk(done=True)
        except httpx.HTTPError as exc:
            raise BackendError(
                f"Cannot reach {self.settings.openai_base_url}. "
                f"Is your model server running? ({exc})",
                retryable=True,
            ) from exc

    async def _embed(self, texts: Iterable[str], *, model: str | None = None) -> list[list[float]]:
        url = f"{self.settings.openai_base_url.rstrip('/')}/embeddings"
        payload = {"model": model or self.settings.models.embed, "input": list(texts)}
        try:
            response = await self.client.post(url, json=payload, headers=self._headers())
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise BackendError(f"Embedding request failed: {exc}", retryable=True) from exc
        return [item["embedding"] for item in response.json().get("data", [])]

    async def _list_models(self) -> list[str]:
        url = f"{self.settings.openai_base_url.rstrip('/')}/models"
        try:
            response = await self.client.get(url, headers=self._headers())
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise BackendError(f"Cannot list models: {exc}", retryable=True) from exc
        return sorted(item["id"] for item in response.json().get("data", []))

    async def health(self) -> dict[str, Any]:
        try:
            models = await self.list_models()
            return {"ok": True, "backend": "openai", "url": self.settings.openai_base_url,
                    "models": models}
        except BackendError as exc:
            return {"ok": False, "backend": "openai", "url": self.settings.openai_base_url,
                    "error": str(exc)}


def _finish_tool_calls(pending: dict[int, dict[str, str]]) -> list[ToolCall]:
    calls = [
        ToolCall(
            name=slot["name"],
            arguments=_as_dict(slot["arguments"]),
            id=slot["id"] or f"call_{index}",
        )
        for index, slot in sorted(pending.items())
        if slot["name"]
    ]
    pending.clear()
    return calls


def _openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate our internal message shape into OpenAI's wire format."""
    out: list[dict[str, Any]] = []
    for message in messages:
        converted = dict(message)
        if message.get("role") == "tool":
            converted = {
                "role": "tool",
                "content": message.get("content", ""),
                "tool_call_id": message.get("tool_call_id") or message.get("name", "tool"),
            }
        elif message.get("tool_calls"):
            converted["tool_calls"] = [
                {
                    "id": call.get("id") or f"call_{index}",
                    "type": "function",
                    "function": {
                        "name": (call.get("function") or call).get("name", ""),
                        "arguments": json.dumps(
                            _as_dict((call.get("function") or call).get("arguments"))
                        ),
                    },
                }
                for index, call in enumerate(message["tool_calls"])
            ]
        # Ollama takes images as a sibling list; OpenAI wants content parts.
        if converted.get("images"):
            images = converted.pop("images")
            converted["content"] = [
                {"type": "text", "text": converted.get("content", "")},
                *[
                    {"type": "image_url", "image_url": {"url": _data_url(image)}}
                    for image in images
                ],
            ]
        out.append(converted)
    return out


def _data_url(image: str) -> str:
    return image if image.startswith("data:") else f"data:image/png;base64,{image}"


def _as_dict(value: Any) -> dict[str, Any]:
    """Tool arguments arrive as a dict or a JSON string depending on the server."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {"_raw": value}
    return {}


def _ns_to_ms(value: Any) -> float | None:
    return round(value / 1_000_000, 1) if isinstance(value, (int, float)) else None


def build_backend(settings: Settings) -> LLMBackend:
    if settings.backend == "openai":
        return OpenAIBackend(settings)
    return OllamaBackend(settings)
