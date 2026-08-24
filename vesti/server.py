"""HTTP API and web UI host.

Binds to 127.0.0.1 by default -- this is your machine, not a service. Set an
`server.api_key` and change the host only if you actually want it reachable from
the rest of your LAN.
"""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .agent import Agent, Event
from .config import Settings, get_settings
from .llm import build_backend
from .memory import MemoryManager, Store
from .persona import PERSONAS
from .plugins import load_plugins
from .router import Router
from .tools import registry

WEB_DIR = Path(__file__).parent / "web"


class ChatRequest(BaseModel):
    message: str
    conversation_id: str | None = None
    persona: str | None = None
    model: str | None = None
    use_tools: bool = True
    images: list[str] | None = None


class State:
    """Process-wide singletons, built once at startup."""

    settings: Settings
    store: Store
    backend: Any
    memory: MemoryManager
    router: Router
    agent: Agent


state = State()


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.settings = get_settings()
    state.store = Store(state.settings.db_path)
    state.backend = build_backend(state.settings)
    state.memory = MemoryManager(state.store, state.backend, state.settings)
    state.router = Router(state.settings, state.backend)
    state.agent = Agent(
        state.settings, state.backend, state.store, state.memory, state.router
    )

    # The CLI may have loaded and reported these already; only speak up if
    # this is the first load in the process (e.g. `uvicorn vesti.server:app`).
    report = load_plugins(state.settings)
    if not report.cached:
        for name, error in report.failed.items():
            print(f"  plugin {name} failed to load: {error}")
        if report.new_tools:
            print(f"  plugins added tools: {', '.join(report.new_tools)}")
    # Any memories saved while the embed model was missing get vectors now.
    asyncio.create_task(_backfill())
    yield
    await state.backend.aclose()
    state.store.close()


async def _backfill() -> None:
    try:
        while await state.memory.backfill_embeddings():
            await asyncio.sleep(0)
    except Exception:
        pass  # embeddings are a nice-to-have, never a startup blocker


app = FastAPI(title="Vesti", version="0.1.0", lifespan=lifespan)


async def require_key(request: Request) -> None:
    expected = state.settings.server.api_key
    if not expected:
        return
    provided = request.headers.get("x-api-key") or request.query_params.get("key", "")
    if provided != expected:
        raise HTTPException(status_code=401, detail="bad or missing api key")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    info = await state.backend.health()
    return {
        **info,
        "persona": state.settings.persona,
        "chat_model": state.settings.models.chat,
        "tools": [tool.name for tool in registry.enabled(state.settings)],
        "memory": state.store.stats() if state.settings.memory.enabled else {"enabled": False},
    }


@app.get("/api/personas")
async def personas() -> list[dict[str, str]]:
    return [
        {"name": p.name, "label": p.label, "description": p.description}
        for p in PERSONAS.values()
    ]


@app.get("/api/models")
async def models() -> dict[str, Any]:
    try:
        available = await state.backend.list_models()
    except Exception as exc:
        return {
            "available": [],
            "error": str(exc),
            "configured": state.settings.models.model_dump(),
            "routing": [],
        }
    await state.router.refresh()
    return {
        "available": available,
        "configured": state.settings.models.model_dump(),
        "routing": state.router.explain(),
    }


@app.get("/api/conversations", dependencies=[Depends(require_key)])
async def conversations() -> list[dict[str, Any]]:
    return state.store.list_conversations()


@app.get("/api/conversations/{conversation_id}", dependencies=[Depends(require_key)])
async def conversation(conversation_id: str) -> dict[str, Any]:
    messages = state.store.get_messages(conversation_id)
    if not messages:
        raise HTTPException(status_code=404, detail="no such conversation")
    return {
        "id": conversation_id,
        "title": state.store.get_title(conversation_id),
        # Tool plumbing is not interesting in a transcript replay.
        "messages": [m for m in messages if m["role"] in {"user", "assistant"} and m["content"]],
    }


@app.delete("/api/conversations/{conversation_id}", dependencies=[Depends(require_key)])
async def delete_conversation(conversation_id: str) -> dict[str, bool]:
    state.store.delete_conversation(conversation_id)
    return {"deleted": True}


@app.get("/api/memories", dependencies=[Depends(require_key)])
async def memories() -> list[dict[str, Any]]:
    return state.store.all_memories()


@app.delete("/api/memories/{memory_id}", dependencies=[Depends(require_key)])
async def delete_memory(memory_id: int) -> dict[str, bool]:
    state.store.delete_memory(memory_id)
    return {"deleted": True}


@app.post("/api/upload", dependencies=[Depends(require_key)])
async def upload(file: UploadFile) -> dict[str, str]:
    """Accept an image for the vision model, returned as base64 for the next turn."""
    raw = await file.read()
    if len(raw) > 20_000_000:
        raise HTTPException(status_code=413, detail="image too large (20MB max)")
    return {"filename": file.filename or "image", "b64": base64.b64encode(raw).decode()}


@app.post("/api/chat", dependencies=[Depends(require_key)])
async def chat(payload: ChatRequest, request: Request) -> StreamingResponse:
    if not payload.message.strip() and not payload.images:
        raise HTTPException(status_code=400, detail="message is empty")
    conversation_id = state.store.ensure_conversation(
        payload.conversation_id, persona=payload.persona or state.settings.persona
    )

    async def stream():
        yield Event("conversation", conversation_id).to_sse()
        try:
            async for event in state.agent.respond(
                conversation_id,
                payload.message,
                images=payload.images,
                persona=payload.persona,
                model=payload.model,
                use_tools=payload.use_tools,
            ):
                if await request.is_disconnected():
                    break
                yield event.to_sse()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            yield Event("error", f"{type(exc).__name__}: {exc}").to_sse()
            yield Event("done").to_sse()

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # stops nginx from swallowing the stream
        },
    )


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/sw.js")
async def service_worker() -> FileResponse:
    """Served from the root so its scope covers the whole app."""
    return FileResponse(
        WEB_DIR / "sw.js",
        media_type="application/javascript",
        headers={"Cache-Control": "no-cache", "Service-Worker-Allowed": "/"},
    )


@app.get("/manifest.webmanifest")
async def manifest() -> FileResponse:
    return FileResponse(
        WEB_DIR / "manifest.webmanifest", media_type="application/manifest+json"
    )


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


def serve(settings: Settings | None = None) -> None:
    import uvicorn

    settings = settings or get_settings()
    uvicorn.run(
        app,
        host=settings.server.host,
        port=settings.server.port,
        log_level="info",
        access_log=False,
    )
