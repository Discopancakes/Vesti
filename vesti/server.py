"""HTTP API and web UI host.

Binds to 127.0.0.1 by default -- this is your machine, not a service. Set an
`server.api_key` and change the host only if you actually want it reachable from
the rest of your LAN.
"""

from __future__ import annotations

import asyncio
import base64
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .agent import Agent, Event
from .config import Settings, get_settings
from .llm import build_backend
from .mcp import MCPManager
from .memory import MemoryManager, Store
from .notify import Notifier
from .persona import PERSONAS
from .plugins import load_plugins
from .rag import DocumentIndex
from .router import Router
from .sandbox import status as sandbox_status
from .schedule import ScheduleError, Scheduler
from .tasks import TaskRunner, wants_background
from .tools import registry
from .voice import Voice, VoiceUnavailable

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
    voice: Voice
    documents: DocumentIndex
    agent: Agent
    tasks: TaskRunner
    scheduler: Scheduler
    notifier: Notifier
    mcp: MCPManager


state = State()


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.settings = get_settings()
    state.store = Store(state.settings.db_path)
    state.backend = build_backend(state.settings)
    state.memory = MemoryManager(state.store, state.backend, state.settings)
    state.router = Router(state.settings, state.backend, state.store)
    state.voice = Voice(state.settings)
    state.documents = DocumentIndex(state.settings, state.store, state.backend)
    state.agent = Agent(
        state.settings,
        state.backend,
        state.store,
        state.memory,
        state.router,
        documents=state.documents,
    )

    # The CLI may have loaded and reported these already; only speak up if
    # this is the first load in the process (e.g. `uvicorn vesti.server:app`).
    state.notifier = Notifier(state.settings, state.store)
    state.tasks = TaskRunner(state.settings, state.store, state.agent)
    state.tasks.subscribe(state.notifier.task_finished)
    await state.tasks.start()
    state.scheduler = Scheduler(state.settings, state.store, state.tasks)
    await state.scheduler.start()

    # MCP servers register their tools before the first request lands.
    state.mcp = MCPManager(state.settings)
    mcp_report = await state.mcp.start()
    for name, error in mcp_report["failed"].items():
        print(f"  MCP server {name} unavailable: {error}")
    if mcp_report["tools"]:
        print(f"  MCP tools: {', '.join(mcp_report['tools'])}")

    report = load_plugins(state.settings)
    if not report.cached:
        for name, error in report.failed.items():
            print(f"  plugin {name} failed to load: {error}")
        if report.new_tools:
            print(f"  plugins added tools: {', '.join(report.new_tools)}")
    # Any memories saved while the embed model was missing get vectors now.
    asyncio.create_task(_backfill())
    if state.settings.rag.reindex_on_start and state.documents.enabled:
        asyncio.create_task(_reindex())
    yield
    await state.scheduler.stop()
    await state.mcp.stop()
    await state.tasks.stop()
    await state.backend.aclose()
    state.store.close()


async def _reindex() -> None:
    """Pick up document changes in the background; never blocks startup."""
    try:
        report = await state.documents.reindex()
        if report.indexed or report.removed:
            print(
                f"  documents: indexed {report.indexed} file(s), "
                f"{report.chunks} chunks, removed {report.removed}"
            )
    except Exception:
        pass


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
        "voice": state.voice.status(),
        "sandbox": sandbox_status(state.settings),
        "notify": state.notifier.status(),
        "mcp": state.mcp.status(),
        "documents": state.documents.stats(),
        "tasks": {
            "queued": len(state.store.list_tasks(status="queued", limit=200)),
            "running": len(state.store.list_tasks(status="running", limit=200)),
            "schedules": len(state.store.list_schedules()),
        },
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


@app.post("/api/transcribe", dependencies=[Depends(require_key)])
async def transcribe(file: UploadFile) -> dict[str, Any]:
    """Speech to text, for the microphone button in the web app."""
    raw = await file.read()
    if len(raw) > 40_000_000:
        raise HTTPException(status_code=413, detail="audio too large (40MB max)")
    suffix = Path(file.filename or "clip.webm").suffix or ".webm"
    try:
        result = await state.voice.transcribe(raw, suffix=suffix)
    except VoiceUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"text": result.text, "language": result.language, "duration": result.duration}


@app.post("/api/speak", dependencies=[Depends(require_key)])
async def speak(payload: dict) -> Response:
    """Text to speech, returned as a WAV the browser can play."""
    text = (payload or {}).get("text", "")
    if not isinstance(text, str) or not text.strip():
        raise HTTPException(status_code=400, detail="text is empty")
    try:
        audio = await state.voice.speak(text[:4000])
    except VoiceUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return Response(content=audio, media_type="audio/wav")


@app.post("/api/chat", dependencies=[Depends(require_key)])
async def chat(payload: ChatRequest, request: Request) -> StreamingResponse:
    if not payload.message.strip() and not payload.images:
        raise HTTPException(status_code=400, detail="message is empty")
    conversation_id = state.store.ensure_conversation(
        payload.conversation_id, persona=payload.persona or state.settings.persona
    )

    # "research X and report back" should not have to finish inside one
    # HTTP request; hand it to the queue and answer immediately.
    if wants_background(payload.message):
        task_id = state.tasks.submit(
            payload.message,
            conversation_id=conversation_id,
            origin="web",
            persona=payload.persona or "",
        )

        async def handoff():
            yield Event("conversation", conversation_id).to_sse()
            yield Event("task", task_id, data={"status": "queued"}).to_sse()
            yield Event(
                "token",
                "On it. I'll work on this in the background and let you know "
                "when it's done.",
            ).to_sse()
            yield Event("done").to_sse()

        return StreamingResponse(handoff(), media_type="text/event-stream")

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


class ScheduleRequest(BaseModel):
    prompt: str
    spec: str
    name: str | None = None
    persona: str | None = None


@app.post("/api/schedules", dependencies=[Depends(require_key)])
async def create_schedule(payload: ScheduleRequest) -> dict[str, Any]:
    """Set up recurring work: 'weekdays at 8am', 'every 30m', or cron."""
    if not payload.prompt.strip():
        raise HTTPException(status_code=400, detail="prompt is empty")
    try:
        return state.scheduler.add(
            payload.prompt,
            payload.spec,
            name=payload.name or "",
            persona=payload.persona or "",
            origin="web",
        )
    except ScheduleError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/schedules", dependencies=[Depends(require_key)])
async def list_schedules() -> list[dict[str, Any]]:
    from .schedule import parse

    rows = state.store.list_schedules()
    for row in rows:
        try:
            row["description"] = parse(row["spec"]).describe()
        except ScheduleError:
            row["description"] = "unparseable"
    return rows


@app.patch("/api/schedules/{schedule_id}", dependencies=[Depends(require_key)])
async def toggle_schedule(schedule_id: str, enabled: bool) -> dict[str, bool]:
    if not state.store.set_schedule_enabled(schedule_id, enabled):
        raise HTTPException(status_code=404, detail="no such schedule")
    return {"enabled": enabled}


@app.delete("/api/schedules/{schedule_id}", dependencies=[Depends(require_key)])
async def delete_schedule(schedule_id: str) -> dict[str, bool]:
    return {"deleted": state.store.delete_schedule(schedule_id)}


class FeedbackRequest(BaseModel):
    rating: str
    conversation_id: str | None = None
    note: str | None = None
    model: str | None = None
    category: str | None = None


@app.post("/api/feedback", dependencies=[Depends(require_key)])
async def feedback(payload: FeedbackRequest) -> dict[str, Any]:
    """Thumbs up/down on an answer.

    A downvote with a note is worth more than the vote: the note is kept as a
    correction in long-term memory, so the same mistake is less likely twice.
    """
    if payload.rating not in {"up", "down"}:
        raise HTTPException(status_code=400, detail="rating must be 'up' or 'down'")

    feedback_id = state.store.add_feedback(
        payload.rating,
        conversation_id=payload.conversation_id or "",
        note=(payload.note or "").strip(),
        model=payload.model or "",
        category=payload.category or "",
    )

    remembered = False
    note = (payload.note or "").strip()
    if payload.rating == "down" and note and state.settings.memory.enabled:
        await state.memory.remember(
            f"Correction from the user: {note}",
            kind="fact",
            source=payload.conversation_id or "feedback",
        )
        remembered = True
    return {"id": feedback_id, "remembered": remembered}


@app.get("/api/feedback", dependencies=[Depends(require_key)])
async def list_feedback(limit: int = 50) -> list[dict[str, Any]]:
    return state.store.feedback_summary(limit=limit)


@app.get("/api/documents", dependencies=[Depends(require_key)])
async def documents() -> dict[str, Any]:
    return state.documents.stats()


@app.post("/api/documents/reindex", dependencies=[Depends(require_key)])
async def reindex_documents(force: bool = False) -> dict[str, Any]:
    if not state.documents.enabled:
        raise HTTPException(
            status_code=400,
            detail="document indexing is off; set rag.enabled and rag.paths in vesti.toml",
        )
    report = await state.documents.reindex(force=force)
    return {
        "indexed": report.indexed,
        "skipped": report.skipped,
        "removed": report.removed,
        "chunks": report.chunks,
        "errors": report.errors,
    }


# ---- background tasks --------------------------------------------------


class TaskRequest(BaseModel):
    prompt: str
    conversation_id: str | None = None
    persona: str | None = None


@app.post("/api/tasks", dependencies=[Depends(require_key)])
async def create_task(payload: TaskRequest) -> dict[str, Any]:
    """Queue work that will outlive this request."""
    if not payload.prompt.strip():
        raise HTTPException(status_code=400, detail="prompt is empty")
    task_id = state.tasks.submit(
        payload.prompt,
        conversation_id=payload.conversation_id or "",
        origin="web",
        persona=payload.persona or "",
    )
    return {"id": task_id, "status": "queued"}


@app.get("/api/tasks", dependencies=[Depends(require_key)])
async def list_tasks(status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
    tasks = state.store.list_tasks(limit=limit, status=status)
    for task in tasks:
        # Live step trace for anything currently being worked on.
        task["progress"] = state.tasks.progress.get(task["id"], [])
    return tasks


@app.get("/api/tasks/{task_id}", dependencies=[Depends(require_key)])
async def get_task(task_id: str) -> dict[str, Any]:
    task = state.store.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="no such task")
    task["progress"] = state.tasks.progress.get(task_id, [])
    if task.get("steps"):
        try:
            task["steps"] = json.loads(task["steps"])
        except json.JSONDecodeError:
            task["steps"] = []
    return task


@app.delete("/api/tasks/{task_id}", dependencies=[Depends(require_key)])
async def cancel_task(task_id: str) -> dict[str, bool]:
    return {"cancelled": state.tasks.cancel(task_id)}


# ---- web push ----------------------------------------------------------


@app.get("/api/push/key")
async def push_key() -> dict[str, Any]:
    """The VAPID public key the browser needs in order to subscribe."""
    return {
        "public_key": state.settings.push.public_key,
        "enabled": state.settings.push.enabled,
    }


@app.post("/api/push/subscribe", dependencies=[Depends(require_key)])
async def push_subscribe(payload: dict) -> dict[str, bool]:
    endpoint = (payload or {}).get("endpoint")
    keys = (payload or {}).get("keys")
    if not endpoint or not isinstance(keys, dict):
        raise HTTPException(status_code=400, detail="endpoint and keys are required")
    state.store.add_subscription(endpoint, keys)
    return {"subscribed": True}


@app.post("/api/push/unsubscribe", dependencies=[Depends(require_key)])
async def push_unsubscribe(payload: dict) -> dict[str, bool]:
    endpoint = (payload or {}).get("endpoint", "")
    if endpoint:
        state.store.remove_subscription(endpoint)
    return {"unsubscribed": True}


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
