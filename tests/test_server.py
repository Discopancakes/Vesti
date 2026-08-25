"""End-to-end tests through the real HTTP app, with a fake Ollama behind it."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from vesti import server


@pytest.fixture
def client(settings, monkeypatch):
    """Boot the real app, but point the backend at a scripted Ollama."""
    turns = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:14b-instruct"}]})
        if path == "/api/embed":
            count = len(json.loads(request.content)["input"])
            return httpx.Response(200, json={"embeddings": [[1.0, 0.0]] * count})
        if path == "/api/chat":
            frames = turns.pop(0) if turns else [
                {"message": {"content": "Hello from the model."}, "done": True}
            ]
            return httpx.Response(200, text="\n".join(json.dumps(f) for f in frames))
        return httpx.Response(404)

    monkeypatch.setattr(server, "get_settings", lambda: settings)

    real_build = server.build_backend

    def build(cfg):
        backend = real_build(cfg)
        backend._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return backend

    monkeypatch.setattr(server, "build_backend", build)

    with TestClient(server.app) as test_client:
        test_client.turns = turns
        yield test_client


def read_sse(response) -> list[dict]:
    events = []
    for line in response.text.splitlines():
        if line.startswith("data:"):
            events.append(json.loads(line[5:].strip()))
    return events


def test_health_reports_the_backend(client):
    body = client.get("/api/health").json()
    assert body["ok"] is True
    assert body["backend"] == "ollama"
    assert "current_time" in body["tools"]


def test_index_and_static_assets_are_served(client):
    assert client.get("/").status_code == 200
    assert "Vesti" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200


def test_service_worker_is_served_at_root_scope(client):
    """A worker served from /static could not control the whole app."""
    response = client.get("/sw.js")
    assert response.status_code == 200
    assert response.headers["service-worker-allowed"] == "/"
    assert "javascript" in response.headers["content-type"]


def test_manifest_is_valid_json_with_icons(client):
    for path in ("/manifest.webmanifest", "/static/manifest.webmanifest"):
        response = client.get(path)
        assert response.status_code == 200
        manifest = json.loads(response.text)
        assert manifest["display"] == "standalone"
        assert manifest["start_url"] == "/"
        assert len(manifest["icons"]) >= 2


def test_every_icon_the_manifest_promises_exists(client):
    manifest = json.loads(client.get("/manifest.webmanifest").text)
    for icon in manifest["icons"]:
        assert client.get(icon["src"]).status_code == 200, icon["src"]
    assert client.get("/static/icons/apple-touch-icon.png").status_code == 200


def test_service_worker_shell_urls_all_resolve(client):
    """A 404 inside the shell list makes install fail silently on iOS."""
    source = client.get("/sw.js").text
    shell = source[source.index("const SHELL = ["): source.index("];")]
    for line in shell.splitlines():
        line = line.strip().strip(",").strip('"')
        if line.startswith("/"):
            assert client.get(line).status_code == 200, line


def test_chat_streams_a_reply(client):
    response = client.post("/api/chat", json={"message": "hi"})
    assert response.status_code == 200
    events = read_sse(response)

    kinds = [e["type"] for e in events]
    assert kinds[0] == "conversation" and kinds[-1] == "done"
    text = "".join(e["text"] for e in events if e["type"] == "token")
    assert "Hello from the model." in text


def test_chat_persists_and_can_be_listed_and_replayed(client):
    response = client.post("/api/chat", json={"message": "remember this"})
    cid = read_sse(response)[0]["text"]

    listing = client.get("/api/conversations").json()
    assert any(item["id"] == cid for item in listing)

    replay = client.get(f"/api/conversations/{cid}").json()
    assert [m["role"] for m in replay["messages"]] == ["user", "assistant"]
    assert replay["messages"][0]["content"] == "remember this"


def test_conversation_continues_across_requests(client):
    cid = read_sse(client.post("/api/chat", json={"message": "one"}))[0]["text"]
    client.post("/api/chat", json={"message": "two", "conversation_id": cid})
    replay = client.get(f"/api/conversations/{cid}").json()
    assert len(replay["messages"]) == 4


def test_empty_message_is_rejected(client):
    assert client.post("/api/chat", json={"message": "   "}).status_code == 400


def test_deleting_a_conversation(client):
    cid = read_sse(client.post("/api/chat", json={"message": "hi"}))[0]["text"]
    assert client.delete(f"/api/conversations/{cid}").json() == {"deleted": True}
    assert client.get(f"/api/conversations/{cid}").status_code == 404


def test_tool_call_surfaces_in_the_stream(client):
    client.turns.append(
        [
            {
                "message": {
                    "content": "",
                    "tool_calls": [{"function": {"name": "current_time", "arguments": {}}}],
                },
                "done": True,
            }
        ]
    )
    client.turns.append([{"message": {"content": "That's the time."}, "done": True}])

    events = read_sse(client.post("/api/chat", json={"message": "time?"}))
    kinds = [e["type"] for e in events]
    assert "tool_start" in kinds and "tool_end" in kinds
    end = next(e for e in events if e["type"] == "tool_end")
    assert end["data"]["ok"] is True


def test_reasoning_is_a_separate_event_not_the_answer(client):
    client.turns.append(
        [{"message": {"content": "<think>2+2</think>It is 4."}, "done": True}]
    )
    events = read_sse(client.post("/api/chat", json={"message": "2+2?"}))
    answer = "".join(e["text"] for e in events if e["type"] == "token")
    thought = "".join(e["text"] for e in events if e["type"] == "reasoning")
    assert answer.strip() == "It is 4."
    assert "2+2" in thought


def test_backend_failure_is_reported_not_crashed(client, monkeypatch):
    def broken(request):
        raise httpx.ConnectError("connection refused")

    server.state.backend._client = httpx.AsyncClient(
        transport=httpx.MockTransport(broken)
    )
    events = read_sse(client.post("/api/chat", json={"message": "hi"}))
    assert any(e["type"] == "error" for e in events)
    assert events[-1]["type"] == "done"


def test_memories_endpoint(client):
    server.state.store.add_memory("The user likes terse answers", kind="preference")
    memories = client.get("/api/memories").json()
    assert memories[0]["text"] == "The user likes terse answers"

    assert client.delete(f"/api/memories/{memories[0]['id']}").json() == {"deleted": True}
    assert client.get("/api/memories").json() == []


def test_personas_endpoint(client):
    names = [p["name"] for p in client.get("/api/personas").json()]
    assert "grok" in names and "coder" in names


def test_api_key_is_enforced_when_set(client, settings):
    settings.server.api_key = "hunter2"
    assert client.get("/api/conversations").status_code == 401
    assert client.get(
        "/api/conversations", headers={"X-API-Key": "hunter2"}
    ).status_code == 200
    settings.server.api_key = ""


# ---- background tasks through the API ----------------------------------


def wait_for(client, task_id, timeout=15.0):
    import time

    deadline = time.time() + timeout
    while time.time() < deadline:
        task = client.get(f"/api/tasks/{task_id}").json()
        if task["status"] not in {"queued", "running"}:
            return task
        time.sleep(0.05)
    raise AssertionError(f"task never finished: {task}")


def test_queue_a_task_and_collect_the_result(client):
    created = client.post("/api/tasks", json={"prompt": "look into it"})
    assert created.status_code == 200
    task_id = created.json()["id"]

    task = wait_for(client, task_id)
    assert task["status"] == "done"
    assert "Hello from the model." in task["result"]


def test_tasks_appear_in_the_listing(client):
    task_id = client.post("/api/tasks", json={"prompt": "something"}).json()["id"]
    wait_for(client, task_id)
    assert any(t["id"] == task_id for t in client.get("/api/tasks").json())


def test_an_empty_task_prompt_is_rejected(client):
    assert client.post("/api/tasks", json={"prompt": "  "}).status_code == 400


def test_unknown_task_is_a_404(client):
    assert client.get("/api/tasks/nope").status_code == 404


def test_a_background_phrasing_is_handed_off_not_streamed(client):
    """'report back' should queue, not block the request."""
    events = read_sse(
        client.post("/api/chat", json={"message": "research the thing and report back"})
    )
    kinds = [e["type"] for e in events]
    assert "task" in kinds
    task_id = next(e["text"] for e in events if e["type"] == "task")
    assert wait_for(client, task_id)["status"] == "done"


def test_a_normal_message_is_not_handed_off(client):
    events = read_sse(client.post("/api/chat", json={"message": "what is 2+2"}))
    assert "task" not in [e["type"] for e in events]


def test_push_key_endpoint_reports_configuration(client):
    body = client.get("/api/push/key").json()
    assert body["enabled"] is False and body["public_key"] == ""


def test_push_subscribe_requires_endpoint_and_keys(client):
    assert client.post("/api/push/subscribe", json={}).status_code == 400
    ok = client.post(
        "/api/push/subscribe",
        json={"endpoint": "https://push.example/abc", "keys": {"p256dh": "k", "auth": "a"}},
    )
    assert ok.json() == {"subscribed": True}
    assert len(server.state.store.list_subscriptions()) == 1

    client.post("/api/push/unsubscribe", json={"endpoint": "https://push.example/abc"})
    assert server.state.store.list_subscriptions() == []


def test_health_reports_queue_and_voice(client):
    body = client.get("/api/health").json()
    assert "queued" in body["tasks"] and "running" in body["tasks"]
    assert "stt" in body["voice"] and "web_push" in body["notify"]


# ---- feedback and citations through the API ----------------------------


def test_feedback_is_accepted_and_stored(client):
    body = client.post(
        "/api/feedback",
        json={"rating": "up", "model": "qwen2.5:14b-instruct", "category": "code"},
    ).json()
    assert body["id"] > 0 and body["remembered"] is False
    assert client.get("/api/feedback").json()[0]["rating"] == "up"


def test_a_downvote_with_a_note_becomes_a_memory(client):
    """The note is worth more than the vote — keep it."""
    body = client.post(
        "/api/feedback",
        json={"rating": "down", "note": "I use Postgres, not MySQL"},
    ).json()
    assert body["remembered"] is True

    memories = client.get("/api/memories").json()
    assert any("Postgres" in memory["text"] for memory in memories)


def test_a_downvote_without_a_note_is_recorded_but_not_remembered(client):
    body = client.post("/api/feedback", json={"rating": "down"}).json()
    assert body["remembered"] is False


def test_an_invalid_rating_is_rejected(client):
    assert client.post("/api/feedback", json={"rating": "sideways"}).status_code == 400


def test_documents_endpoint_reports_status(client):
    body = client.get("/api/documents").json()
    assert body["enabled"] is False and body["files"] == 0


def test_reindex_is_refused_when_rag_is_off(client):
    assert client.post("/api/documents/reindex").status_code == 400


def test_an_explicit_config_is_what_actually_gets_served(tmp_path, monkeypatch):
    """`vesti --config other.toml serve` must serve other.toml, not the default."""
    from vesti import config as config_module
    from vesti.__main__ import main

    custom = tmp_path / "custom.toml"
    custom.write_text(
        'persona = "coder"\n\n[server]\nport = 9911\n\n[models]\nchat = "custom:7b"\n'
    )

    served = {}
    monkeypatch.setattr(
        "vesti.server.serve", lambda settings: served.update(settings=settings)
    )
    monkeypatch.setattr(config_module, "_cached", None)

    main(["--config", str(custom), "serve"])

    assert served["settings"].models.chat == "custom:7b"
    # And the process-wide settings the lifespan reads agree.
    assert config_module.get_settings().models.chat == "custom:7b"
    assert config_module.get_settings().persona == "coder"
    monkeypatch.setattr(config_module, "_cached", None)
