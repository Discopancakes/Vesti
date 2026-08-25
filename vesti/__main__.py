"""Command-line entry point: `vesti serve`, `vesti chat`, `vesti ask`, ..."""

from __future__ import annotations

import argparse
import asyncio
import sys

from .config import get_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vesti",
        description="A fully local, Grok-style AI assistant.",
    )
    parser.add_argument("--config", help="path to a vesti.toml", default=None)
    sub = parser.add_subparsers(dest="command")

    serve = sub.add_parser("serve", help="run the web UI and HTTP API (default)")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)

    sub.add_parser("chat", help="chat in the terminal")

    ask = sub.add_parser("ask", help="ask one question and print the answer")
    ask.add_argument("question", nargs="+")
    ask.add_argument("--persona", default=None)
    ask.add_argument("--model", default=None)
    ask.add_argument("--no-tools", action="store_true")

    telegram = sub.add_parser("telegram", help="run the Telegram bridge")
    telegram.add_argument("--token", default=None, help="bot token from @BotFather")

    sub.add_parser("doctor", help="check the local setup and report what is missing")
    sub.add_parser("models", help="list local models and how requests route to them")

    plugin = sub.add_parser("plugin", help="add or inspect plugins")
    plugin_sub = plugin.add_subparsers(dest="plugin_command")
    plugin_new = plugin_sub.add_parser("new", help="scaffold a new plugin")
    plugin_new.add_argument("name")
    plugin_sub.add_parser("list", help="show installed plugins and their tools")

    tasks = sub.add_parser("tasks", help="inspect background tasks")
    tasks.add_argument("--status", default=None, help="queued | running | done | failed")
    tasks.add_argument("--show", default=None, metavar="ID", help="print one task in full")
    tasks.add_argument("--cancel", default=None, metavar="ID")

    sub.add_parser("mcp", help="show configured MCP servers and their tools")

    index = sub.add_parser("index", help="index your documents for retrieval")
    index.add_argument("--force", action="store_true", help="re-read every file")
    index.add_argument("--search", default=None, metavar="QUERY")

    every = sub.add_parser("every", help="manage recurring work")
    every.add_argument("spec", nargs="?", help='e.g. "weekdays at 8am", "every 30m"')
    every.add_argument("prompt", nargs="?", help="what to do each time")
    every.add_argument("--list", action="store_true")
    every.add_argument("--remove", default=None, metavar="ID")
    every.add_argument("--pause", default=None, metavar="ID")
    every.add_argument("--resume", default=None, metavar="ID")

    push = sub.add_parser("push", help="web push notifications")
    push_sub = push.add_subparsers(dest="push_command")
    push_sub.add_parser("keys", help="generate a VAPID keypair for vesti.toml")
    push_sub.add_parser("status", help="show push configuration and subscribers")

    args = parser.parse_args(argv)

    from .config import load_settings, set_settings

    settings = load_settings(args.config) if args.config else get_settings()
    # Everything downstream (including the server's lifespan) reads the
    # process-wide settings, so an explicit --config has to become those.
    set_settings(settings)

    command = args.command or "serve"

    # Plugins register tools, so they must load before anything reads the
    # registry -- serve, chat, ask and doctor alike. The `plugin` subcommand
    # loads them itself and reports in more detail.
    if command != "plugin":
        from .plugins import load_plugins

        report = load_plugins(settings)
        for name, error in report.failed.items():
            print(f"plugin {name} failed to load: {error}", file=sys.stderr)

    if command == "serve":
        if args.host:
            settings.server.host = args.host
        if args.port:
            settings.server.port = args.port
        from .server import serve as run_server

        url = f"http://{settings.server.host}:{settings.server.port}"
        print(f"Vesti is up at {url}  (backend: {settings.backend})")
        run_server(settings)
        return 0

    if command == "chat":
        from .cli import run

        return asyncio.run(run(settings))

    if command == "ask":
        return asyncio.run(
            _ask(
                settings,
                " ".join(args.question),
                persona=args.persona,
                model=args.model,
                use_tools=not args.no_tools,
            )
        )

    if command == "telegram":
        if args.token:
            settings.telegram.token = args.token
        from .telegram import run as run_telegram

        return asyncio.run(run_telegram(settings))

    if command == "doctor":
        return asyncio.run(_doctor(settings))

    if command == "plugin":
        return _plugin(settings, args)

    if command == "tasks":
        return _tasks(settings, args)

    if command == "index":
        return asyncio.run(_index(settings, args))

    if command == "mcp":
        return asyncio.run(_mcp(settings))

    if command == "every":
        return _every(settings, args)

    if command == "push":
        return _push(settings, args)

    if command == "models":
        return asyncio.run(_models(settings))

    parser.print_help()
    return 1


async def _ask(settings, question: str, **kwargs) -> int:
    from .agent import Agent
    from .llm import build_backend
    from .memory import MemoryManager, Store

    store = Store(settings.db_path)
    backend = build_backend(settings)
    memory = MemoryManager(store, backend, settings)
    agent = Agent(settings, backend, store, memory)
    conversation_id = store.create_conversation(title="ask")

    status = 0
    async for event in agent.respond(conversation_id, question, **kwargs):
        if event.type == "token":
            print(event.text, end="", flush=True)
        elif event.type == "tool_start":
            print(f"\n[{event.text}]", file=sys.stderr, flush=True)
        elif event.type == "error":
            print(f"\nerror: {event.text}", file=sys.stderr)
            status = 1
    print()
    await backend.aclose()
    store.close()
    return status


async def _doctor(settings) -> int:
    """Tell the user exactly what is and is not working, and what to run next."""
    from .llm import build_backend
    from .memory import Store
    from .tools import registry

    backend = build_backend(settings)
    print(f"backend        {settings.backend} @ "
          f"{settings.ollama_url if settings.backend == 'ollama' else settings.openai_base_url}")

    health = await backend.health()
    ok = bool(health.get("ok"))
    print(f"connection     {'OK' if ok else 'FAILED — ' + health.get('error', '')}")

    available = set(health.get("models", []))
    problems: list[str] = []
    if ok:
        for role in ("chat", "fast", "embed", "vision"):
            name = getattr(settings.models, role)
            if not name:
                continue
            # Ollama reports "name:tag"; a bare name should still count as present.
            present = name in available or any(m.split(":")[0] == name.split(":")[0]
                                               for m in available)
            print(f"model.{role:<9}{name} {'OK' if present else 'MISSING'}")
            if not present:
                problems.append(f"ollama pull {name}")
    else:
        problems.append("start your model server (e.g. `ollama serve`)")

    store = Store(settings.db_path)
    stats = store.stats()
    print(f"database       {settings.db_path} "
          f"({stats['memories']} memories, {stats['messages']} messages)")
    store.close()

    print(f"workspace      {settings.workspace_path}")
    print(f"tools          {', '.join(t.name for t in registry.enabled(settings)) or 'none'}")
    if not settings.tools.allow_shell:
        print("               (shell disabled — set tools.allow_shell = true to enable)")

    from .sandbox import status as sandbox_status

    sandbox = sandbox_status(settings)
    if sandbox.get("error"):
        print(f"sandbox        {sandbox['error']}")
        problems.append("install bubblewrap, or set tools.sandbox = \"auto\"")
    elif sandbox["active"]:
        print(f"sandbox        {sandbox['detail']}")
    else:
        print("sandbox        none — run_python and shell execute as your user")
        if settings.tools.allow_shell:
            print("               (shell is enabled; consider installing bubblewrap)")

    from .voice import Voice

    voice = Voice(settings)
    if settings.voice.enabled:
        status = voice.status()
        stt = "OK" if status["stt"]["available"] else "MISSING (faster-whisper)"
        tts = "OK" if status["tts"]["available"] else "MISSING (piper)"
        print(f"voice          speech-to-text {stt}, text-to-speech {tts}")
        if not status["stt"]["available"] or not status["tts"]["available"]:
            problems.append('pip install "vesti[voice]"')
    else:
        print("voice          disabled (set voice.enabled = true)")

    if settings.tools.search_backend == "searxng":
        import httpx

        try:
            async with httpx.AsyncClient(timeout=5) as client:
                await client.get(settings.tools.searxng_url, follow_redirects=True)
            print(f"search         SearXNG @ {settings.tools.searxng_url} OK")
        except Exception:
            print(f"search         SearXNG @ {settings.tools.searxng_url} UNREACHABLE")
            problems.append("start SearXNG, or set tools.search_backend = \"duckduckgo\"")
    else:
        print(f"search         {settings.tools.search_backend}")

    await backend.aclose()

    if problems:
        print("\nTo fix:")
        for problem in problems:
            print(f"  {problem}")
        return 1
    print("\nEverything checks out.")
    return 0


async def _index(settings, args) -> int:
    from .llm import build_backend
    from .memory import Store
    from .rag import DocumentIndex

    store = Store(settings.db_path)
    backend = build_backend(settings)
    documents = DocumentIndex(settings, store, backend)
    try:
        if not documents.enabled:
            print(
                "Document indexing is off. In vesti.toml:\n\n"
                "  [rag]\n"
                "  enabled = true\n"
                '  paths = ["~/notes", "~/projects/docs"]'
            )
            return 1

        if args.search:
            hits = await documents.search(args.search, limit=settings.rag.top_k)
            if not hits:
                print("no matches")
                return 0
            for hit in hits:
                excerpt = hit["text"].strip().replace("\n", " ")[:160]
                print(f"{hit['score']:.3f}  {hit['path']}\n       {excerpt}\n")
            return 0

        print(f"indexing {', '.join(documents.roots)}")
        report = await documents.reindex(force=args.force)
        print(
            f"  {report.indexed} file(s) indexed, {report.skipped} unchanged, "
            f"{report.removed} removed, {report.chunks} chunks"
        )
        for path, error in report.errors.items():
            print(f"  error {path}: {error}")
        stats = documents.stats()
        if stats["chunks"] and not stats["embedded"]:
            print("  (no embeddings — pull the embed model for semantic search)")
        return 0
    finally:
        await backend.aclose()
        store.close()


async def _mcp(settings) -> int:
    from .mcp import MCPManager

    if not settings.mcp:
        print("No MCP servers configured. Add one to vesti.toml:\n")
        print("  [mcp.filesystem]")
        print('  command = "npx"')
        print('  args = ["-y", "@modelcontextprotocol/server-filesystem", "~/notes"]')
        return 0

    manager = MCPManager(settings)
    report = await manager.start()
    try:
        for name, connection in manager.connections.items():
            print(f"{name}  ({connection.transport})")
            for tool in connection.tools:
                print(f"    {name}_{tool.name:<28} {tool.description[:60]}")
        for name, error in report["failed"].items():
            print(f"{name}  FAILED: {error}")
        if not settings.tools.allow_mcp:
            print("\ntools.allow_mcp is false — these are not offered to the model")
    finally:
        await manager.stop()
    return 1 if report["failed"] else 0


def _tasks(settings, args) -> int:
    from .memory import Store

    store = Store(settings.db_path)
    try:
        if args.cancel:
            ok = store.cancel_task(args.cancel)
            print("Cancelled." if ok else "Nothing to cancel (already finished?).")
            return 0 if ok else 1

        if args.show:
            task = store.get_task(args.show)
            if not task:
                print(f"no task {args.show}", file=sys.stderr)
                return 1
            print(f"{task['id']}  {task['status']}")
            print(f"prompt: {task['prompt']}\n")
            if task["steps"]:
                import json as _json

                try:
                    for step in _json.loads(task["steps"]):
                        print(f"  - {step}")
                    print()
                except ValueError:
                    pass
            print(task["error"] or task["result"] or "(no output)")
            return 0

        rows = store.list_tasks(status=args.status)
        if not rows:
            print("no background tasks")
            return 0
        for row in rows:
            prompt = row["prompt"].replace("\n", " ")[:58]
            print(f"{row['id']}  {row['status']:<10} {prompt}")
        return 0
    finally:
        store.close()


def _every(settings, args) -> int:
    from .memory import Store
    from .schedule import ScheduleError, Scheduler, parse

    store = Store(settings.db_path)
    try:
        if args.remove:
            print("Removed." if store.delete_schedule(args.remove) else "No such schedule.")
            return 0
        for flag, enabled in ((args.pause, False), (args.resume, True)):
            if flag:
                ok = store.set_schedule_enabled(flag, enabled)
                print(("Paused." if not enabled else "Resumed.") if ok else "No such schedule.")
                return 0 if ok else 1

        if args.list or not args.spec:
            rows = store.list_schedules()
            if not rows:
                print("No schedules.\n")
                print('  vesti every "weekdays at 8am" "summarise anything new in my notes"')
                return 0
            for row in rows:
                try:
                    description = parse(row["spec"]).describe()
                except ScheduleError:
                    description = "unparseable"
                state = "" if row["enabled"] else "  (paused)"
                print(f"{row['id']}  {description}{state}")
                print(f"            {row['prompt'][:66]}")
            return 0

        if not args.prompt:
            print('give it something to do, e.g.\n'
                  '  vesti every "every 2 hours" "check the build and tell me if it broke"',
                  file=sys.stderr)
            return 1

        # The scheduler only needs the queue to fire; adding does not.
        scheduler = Scheduler(settings, store, tasks=None)
        try:
            created = scheduler.add(args.prompt, args.spec, origin="cli")
        except ScheduleError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"Scheduled {created['description']}  (next: {created['next_run_at']})")
        print(f"  {created['id']}")
        print("\nRuns when `vesti serve` or `vesti telegram` is running.")
        return 0
    finally:
        store.close()


def _push(settings, args) -> int:
    from .memory import Store
    from .notify import WebPush, generate_vapid_keys

    if args.push_command == "keys":
        try:
            keys = generate_vapid_keys()
        except ImportError:
            print(
                'cryptography is not installed. Install it with:\n'
                '  pip install "vesti[push]"',
                file=sys.stderr,
            )
            return 1
        print("Add this to vesti.toml:\n")
        print("[push]")
        print("enabled = true")
        print(f'public_key = "{keys["public_key"]}"')
        print(f'private_key = "{keys["private_key"]}"')
        print('contact = "you@example.com"')
        print("\nKeep the private key private; anyone with it can push to your devices.")
        return 0

    store = Store(settings.db_path)
    try:
        status = WebPush(settings, store).status()
        print(f"enabled        {status['enabled']}")
        keys_state = "set" if status["configured"] else "MISSING — run `vesti push keys`"
        print(f"keys           {keys_state}")
        library = (
            "pywebpush installed"
            if status["library"]
            else 'MISSING — pip install "vesti[push]"'
        )
        print(f"library        {library}")
        print(f"subscriptions  {status['subscriptions']}")
        return 0
    finally:
        store.close()


def _plugin(settings, args) -> int:
    from .plugins import LoadReport, load_plugins, plugins_dir, scaffold

    if args.plugin_command == "new":
        try:
            path = scaffold(settings, args.name)
        except (FileExistsError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"Created {path}\n")
        print("Next:")
        print("  1. edit it")
        print("  2. add its tool name to tools.enabled in vesti.toml")
        print("  3. restart vesti")
        return 0

    directory = plugins_dir(settings)
    print(f"plugins directory: {directory}")
    if not directory.exists():
        print("  (does not exist yet — run `vesti plugin new <name>`)")
        return 0

    report: LoadReport = load_plugins(settings)
    if not report.loaded and not report.failed:
        print("  (no plugins installed)")
    for name in report.loaded:
        print(f"  OK      {name}")
    for name, error in report.failed.items():
        print(f"  BROKEN  {name}: {error}")
    if report.new_tools:
        print(f"\ntools added: {', '.join(report.new_tools)}")
        missing = [t for t in report.new_tools if t not in settings.tools.enabled]
        if missing:
            print(f"not yet enabled: {', '.join(missing)}")
            print("add them to tools.enabled in vesti.toml to switch them on")
    return 0


async def _models(settings) -> int:
    from .llm import build_backend
    from .router import Router

    backend = build_backend(settings)
    try:
        names = await backend.list_models()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        await backend.aclose()
        return 1

    print("installed:")
    for name in names:
        print(f"  {name}")

    router = Router(settings, backend)
    await router.refresh()
    print("\nrouting:" if settings.router.enabled else "\nrouting: (disabled)")
    for row in router.explain():
        print(f"  {row['category']:<10} {row['model']}")
    await backend.aclose()
    return 0


if __name__ == "__main__":
    sys.exit(main())
