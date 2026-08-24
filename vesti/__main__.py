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

    args = parser.parse_args(argv)

    from .config import load_settings

    settings = load_settings(args.config) if args.config else get_settings()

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
