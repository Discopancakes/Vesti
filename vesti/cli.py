"""Terminal chat client.

The web UI is nicer, but a terminal client that talks to the backend directly
means you can use Vesti over SSH without exposing a port.
"""

from __future__ import annotations

import asyncio
import sys

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel

from .agent import Agent
from .config import Settings, get_settings
from .llm import build_backend
from .memory import MemoryManager, Store
from .persona import PERSONAS, get_persona
from .tools import registry

HELP = """
[bold]Commands[/bold]
  /new                start a fresh conversation
  /persona <name>     switch persona ({personas})
  /model <name>       switch model for this session
  /tools              list the tools that are enabled
  /memories           show what has been remembered
  /forget <id>        delete a memory
  /health             check the model server
  /help               this text
  /quit               exit
"""


async def run(settings: Settings | None = None) -> int:
    settings = settings or get_settings()
    console = Console()
    store = Store(settings.db_path)
    backend = build_backend(settings)
    memory = MemoryManager(store, backend, settings)
    agent = Agent(settings, backend, store, memory)

    persona = settings.persona
    model: str | None = None
    conversation_id = store.create_conversation(persona=persona)

    health = await backend.health()
    if health.get("ok"):
        console.print(
            f"[bold magenta]Vesti[/bold magenta] · {settings.models.chat} · "
            f"{len(registry.enabled(settings))} tools · [dim]/help for commands[/dim]\n"
        )
    else:
        console.print(
            Panel(
                f"[red]{health.get('error', 'model server unreachable')}[/red]\n\n"
                "Start your local model server, then try again:\n"
                "  [bold]ollama serve[/bold]",
                title="No backend",
                border_style="red",
            )
        )

    while True:
        try:
            line = console.input("[bold cyan]you ›[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not line:
            continue

        if line.startswith("/"):
            command, _, argument = line[1:].partition(" ")
            argument = argument.strip()
            if command in {"quit", "exit", "q"}:
                break
            if command == "new":
                conversation_id = store.create_conversation(persona=persona)
                console.print("[dim]new conversation[/dim]\n")
            elif command == "persona":
                if argument in PERSONAS:
                    persona = argument
                    console.print(f"[dim]persona → {get_persona(persona).label}[/dim]\n")
                else:
                    console.print(f"[red]unknown persona[/red] (have: {', '.join(PERSONAS)})\n")
            elif command == "model":
                model = argument or None
                console.print(f"[dim]model → {model or settings.models.chat}[/dim]\n")
            elif command == "tools":
                for tool in registry.enabled(settings):
                    flag = "[yellow]![/yellow]" if tool.dangerous else " "
                    console.print(f" {flag} [bold]{tool.name}[/bold] — {tool.description[:90]}")
                console.print()
            elif command == "memories":
                rows = store.all_memories(limit=100)
                if not rows:
                    console.print("[dim]nothing remembered yet[/dim]\n")
                for row in rows:
                    console.print(f"  [dim]{row['id']:>4}[/dim] [{row['kind']}] {row['text']}")
                console.print()
            elif command == "forget" and argument.isdigit():
                store.delete_memory(int(argument))
                console.print(f"[dim]forgot {argument}[/dim]\n")
            elif command == "health":
                console.print(await backend.health(), "\n")
            else:
                console.print(HELP.format(personas=", ".join(PERSONAS)))
            continue

        answer = ""
        console.print("[bold magenta]vesti ›[/bold magenta]")
        with Live(console=console, refresh_per_second=12, vertical_overflow="visible") as live:
            async for event in agent.respond(
                conversation_id, line, persona=persona, model=model
            ):
                if event.type == "token":
                    answer += event.text
                    live.update(Markdown(answer))
                elif event.type == "tool_start":
                    live.update(Markdown(answer + f"\n\n> ⚙ `{event.text}` …"))
                elif event.type == "tool_end":
                    mark = "✓" if event.data.get("ok") else "✗"
                    live.update(Markdown(answer + f"\n\n> {mark} `{event.text}`"))
                elif event.type == "error":
                    live.update(Markdown(answer + f"\n\n**Error:** {event.text}"))
            live.update(Markdown(answer) if answer else Markdown("*(no output)*"))
        console.print()

    await backend.aclose()
    store.close()
    return 0


def main() -> int:
    try:
        return asyncio.run(run())
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
