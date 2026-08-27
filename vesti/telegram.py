"""Telegram bridge.

Uses long polling rather than webhooks, so the machine running Vesti needs no
public address, no port forwarding, and no TLS certificate -- it dials out to
Telegram and holds the connection open.

Worth being clear-eyed about the tradeoff: everything else in Vesti stays on
your hardware, but a Telegram message is delivered through Telegram's servers.
The models and your memory stay local; the text of the conversation does not.
"""

from __future__ import annotations

import asyncio
import html
import logging
import re
from typing import Any

import httpx

from .agent import Agent
from .config import Settings
from .llm import build_backend
from .memory import MemoryManager, Store
from .notify import Notifier
from .persona import PERSONAS
from .rag import DocumentIndex
from .schedule import ScheduleError, Scheduler
from .tasks import TaskRunner, wants_background

log = logging.getLogger("vesti.telegram")

API = "https://api.telegram.org"
# Telegram rejects messages over 4096 characters.
MAX_MESSAGE = 4096

HELP = (
    "<b>Vesti</b> — running on a machine at home.\n\n"
    "Just talk to me normally. Commands:\n"
    "/new — start a fresh conversation\n"
    "/persona <i>name</i> — switch style ({personas})\n"
    "/tools — what I can do\n"
    "/memories — what I've remembered about you\n"
    "/forget <i>id</i> — delete a memory\n"
    "/tasks — background work\n/every <i>spec</i> | <i>prompt</i> — recurring work\n/schedules — what is scheduled\n/unschedule <i>id</i> — remove one\n/cancel <i>id</i> — stop a background task\n/status — model and backend health\n"
    "/help — this message"
)


class TelegramBridge:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.store = Store(settings.db_path)
        self.backend = build_backend(settings)
        self.memory = MemoryManager(self.store, self.backend, settings)
        self.documents = DocumentIndex(settings, self.store, self.backend)
        self.agent = Agent(
            settings, self.backend, self.store, self.memory,
            documents=self.documents,
        )
        self.notifier = Notifier(settings, self.store)
        self.notifier.telegram_send = self._send_task_result
        self.tasks = TaskRunner(settings, self.store, self.agent)
        self.tasks.subscribe(self.notifier.task_finished)
        self.scheduler = Scheduler(settings, self.store, self.tasks)
        self.client = httpx.AsyncClient(timeout=70.0)
        self.offset = 0
        self.me: dict[str, Any] = {}
        # Per-chat state so a group and a DM don't share a conversation.
        self.personas: dict[int, str] = {}
        self.conversations: dict[int, str] = {}
        self._busy: set[int] = set()

    # ---- transport -----------------------------------------------------

    @property
    def base(self) -> str:
        return f"{API}/bot{self.settings.telegram.token}"

    async def call(self, method: str, **params: Any) -> dict[str, Any]:
        try:
            response = await self.client.post(f"{self.base}/{method}", json=params)
            payload = response.json()
        except httpx.HTTPError as exc:
            log.warning("telegram %s failed: %s", method, exc)
            return {}
        if not payload.get("ok"):
            # "message is not modified" is expected while throttling edits.
            description = payload.get("description", "")
            if "not modified" not in description:
                log.warning("telegram %s rejected: %s", method, description)
            return {}
        return payload.get("result", {})

    # ---- lifecycle -----------------------------------------------------

    async def run(self) -> int:
        if not self.settings.telegram.token:
            print(
                "No Telegram token configured.\n\n"
                "  1. Message @BotFather on Telegram and send /newbot\n"
                "  2. Put the token it gives you in vesti.toml:\n\n"
                "       [telegram]\n"
                "       enabled = true\n"
                '       token = "123456:ABC-your-token"\n\n'
                "     (or set VESTI_TELEGRAM__TOKEN in the environment)"
            )
            return 1

        self.me = await self.call("getMe")
        if not self.me:
            print("Telegram rejected that token. Check it with @BotFather.")
            return 1

        await self.tasks.start()
        await self.scheduler.start()
        print(f"Telegram bridge live as @{self.me.get('username')}. Ctrl-C to stop.")
        if not self.settings.telegram.allowed_users:
            print("No allowed_users set — the first person to message the bot claims it.")

        try:
            while True:
                updates = await self.call(
                    "getUpdates",
                    offset=self.offset,
                    timeout=25,
                    allowed_updates=["message"],
                )
                for update in updates or []:
                    self.offset = update["update_id"] + 1
                    message = update.get("message")
                    if message:
                        # Handle concurrently so one slow answer doesn't
                        # block everyone else's messages.
                        asyncio.create_task(self._guarded(message))
        except (KeyboardInterrupt, asyncio.CancelledError):
            print("\nstopped")
        finally:
            await self.scheduler.stop()
            await self.tasks.stop()
            await self.client.aclose()
            await self.backend.aclose()
            self.store.close()
        return 0

    async def _guarded(self, message: dict[str, Any]) -> None:
        try:
            await self.handle(message)
        except Exception:
            log.exception("failed handling update")

    # ---- access control ------------------------------------------------

    def is_allowed(self, user: dict[str, Any]) -> bool:
        allowed = self.settings.telegram.allowed_users
        if not allowed:
            # Trust-on-first-use: claim the bot for whoever speaks first.
            username = user.get("username")
            claim = f"@{username}" if username else str(user["id"])
            allowed.append(claim)
            log.info("bot claimed by %s — add this to vesti.toml allowed_users", claim)
            print(f"\nBot claimed by {claim}. Add to vesti.toml to make it permanent:\n"
                  f'  [telegram]\n  allowed_users = ["{claim}"]\n')
            return True
        identifiers = {str(user["id"])}
        if user.get("username"):
            identifiers.add(f"@{user['username']}")
            identifiers.add(user["username"])
        return bool(identifiers & set(allowed))

    def should_answer(self, message: dict[str, Any], text: str) -> bool:
        chat_type = message.get("chat", {}).get("type", "private")
        if chat_type == "private":
            return True
        if not self.settings.telegram.group_requires_mention:
            return True
        username = self.me.get("username", "")
        if username and f"@{username}" in text:
            return True
        # A reply to one of the bot's own messages continues the thread.
        replied = message.get("reply_to_message", {}).get("from", {})
        return replied.get("id") == self.me.get("id")

    # ---- message handling ----------------------------------------------

    async def handle(self, message: dict[str, Any]) -> None:
        chat_id = message["chat"]["id"]
        user = message.get("from") or {}
        text = message.get("text") or message.get("caption") or ""

        if not self.is_allowed(user):
            await self.call(
                "sendMessage",
                chat_id=chat_id,
                text="This bot is private.",
            )
            return

        if not self.should_answer(message, text):
            return

        # Strip the @mention so the model doesn't see it.
        username = self.me.get("username", "")
        if username:
            text = text.replace(f"@{username}", "").strip()

        # An unrecognised slash command falls through to the model, so it can
        # answer "/summarise this" rather than complaining about syntax.
        if text.startswith("/") and await self.command(chat_id, text):
            return

        images = await self.collect_images(message)
        if not text and not images:
            return
        if not text and images:
            text = "What's in this image?"

        # "research X and report back" should not hold the chat open; queue it
        # and reply when it lands.
        if wants_background(text) and not images:
            task_id = self.tasks.submit(
                text,
                conversation_id=self.conversations.get(chat_id, ""),
                origin=f"telegram:{chat_id}",
                persona=self.personas.get(chat_id, ""),
            )
            await self.send(
                chat_id,
                f"On it — working on that in the background.\n"
                f"<code>{task_id}</code> · /tasks to check on it",
            )
            return

        if chat_id in self._busy:
            await self.call(
                "sendMessage", chat_id=chat_id, text="Still working on the last one…"
            )
            return

        self._busy.add(chat_id)
        try:
            await self.answer(chat_id, text, images)
        finally:
            self._busy.discard(chat_id)

    async def collect_images(self, message: dict[str, Any]) -> list[str]:
        """Download any attached photo and return it base64-encoded."""
        import base64

        photos = message.get("photo") or []
        if not photos:
            return []
        # Telegram sends several sizes; the last is the largest.
        file_id = photos[-1]["file_id"]
        info = await self.call("getFile", file_id=file_id)
        path = info.get("file_path")
        if not path:
            return []
        try:
            response = await self.client.get(
                f"{API}/file/bot{self.settings.telegram.token}/{path}"
            )
            response.raise_for_status()
        except httpx.HTTPError:
            return []
        return [base64.b64encode(response.content).decode()]

    async def command(self, chat_id: int, text: str) -> bool:
        """Handle a slash command. Returns True if it was one."""
        command, _, argument = text[1:].partition(" ")
        command = command.split("@")[0].strip().lower()
        argument = argument.strip()

        if command in {"start", "help"}:
            await self.send(chat_id, HELP.format(personas=", ".join(PERSONAS)))
        elif command == "new":
            self.conversations.pop(chat_id, None)
            await self.send(chat_id, "Fresh conversation. What's up?")
        elif command == "persona":
            if argument in PERSONAS:
                self.personas[chat_id] = argument
                await self.send(chat_id, f"Persona set to <b>{argument}</b>.")
            else:
                await self.send(
                    chat_id, f"Pick one of: {', '.join(PERSONAS)}"
                )
        elif command == "tools":
            from .tools import registry

            lines = [
                f"• <code>{tool.name}</code> — {html.escape(tool.description.split('.')[0])}"
                for tool in registry.enabled(self.settings)
            ]
            await self.send(chat_id, "<b>Tools</b>\n" + "\n".join(lines))
        elif command == "memories":
            rows = self.store.all_memories(limit=40)
            if not rows:
                await self.send(chat_id, "Nothing remembered yet.")
            else:
                lines = [
                    f"<code>{row['id']}</code> [{row['kind']}] {html.escape(row['text'])}"
                    for row in rows
                ]
                await self.send(chat_id, "<b>Memory</b>\n" + "\n".join(lines))
        elif command == "forget" and argument.isdigit():
            self.store.delete_memory(int(argument))
            await self.send(chat_id, f"Forgot {argument}.")
        elif command == "tasks":
            rows = self.store.list_tasks(limit=10)
            if not rows:
                await self.send(chat_id, "No background tasks.")
            else:
                lines = []
                for row in rows:
                    mark = {"done": "✅", "failed": "❌", "running": "⏳",
                            "queued": "•", "cancelled": "🚫"}.get(row["status"], "•")
                    lines.append(
                        f"{mark} <code>{row['id']}</code> "
                        f"{html.escape(row['prompt'][:60])}"
                    )
                await self.send(chat_id, "<b>Tasks</b>\n" + "\n".join(lines))
        elif command == "cancel" and argument:
            ok = self.tasks.cancel(argument)
            await self.send(chat_id, "Cancelled." if ok else "Nothing to cancel.")
        elif command == "every":
            # /every weekdays at 8am | summarise my notes
            spec, _, prompt = argument.partition("|")
            if not spec.strip() or not prompt.strip():
                await self.send(
                    chat_id,
                    "Usage: <code>/every weekdays at 8am | summarise my notes</code>\n"
                    "Also accepts <code>every 30m</code> or cron.",
                )
            else:
                try:
                    created = self.scheduler.add(
                        prompt.strip(),
                        spec.strip(),
                        persona=self.personas.get(chat_id, ""),
                        origin=f"telegram:{chat_id}",
                    )
                except ScheduleError as exc:
                    await self.send(chat_id, f"Couldn't read that schedule: {html.escape(str(exc))}")
                else:
                    await self.send(
                        chat_id,
                        f"Scheduled <b>{html.escape(created['description'])}</b>\n"
                        f"Next run {created['next_run_at']}\n"
                        f"<code>{created['id']}</code>",
                    )
        elif command == "schedules":
            from .schedule import parse as parse_spec

            rows = self.store.list_schedules()
            if not rows:
                await self.send(chat_id, "No schedules. Try <code>/every</code>.")
            else:
                lines = []
                for row in rows:
                    try:
                        description = parse_spec(row["spec"]).describe()
                    except ScheduleError:
                        description = "unparseable"
                    mark = "" if row["enabled"] else "(paused) "
                    lines.append(
                        f"• <code>{row['id']}</code> {mark}{html.escape(description)}\n"
                        f"  {html.escape(row['prompt'][:70])}"
                    )
                await self.send(chat_id, "<b>Schedules</b>\n" + "\n".join(lines))
        elif command == "unschedule" and argument:
            ok = self.store.delete_schedule(argument.strip())
            await self.send(chat_id, "Removed." if ok else "No such schedule.")
        elif command == "status":
            health = await self.backend.health()
            state = "up" if health.get("ok") else f"down — {health.get('error', '')}"
            await self.send(
                chat_id,
                f"<b>Backend</b> {html.escape(str(health.get('backend')))} {html.escape(state)}\n"
                f"<b>Model</b> <code>{html.escape(self.settings.models.chat)}</code>",
            )
        else:
            return False
        return True

    async def answer(self, chat_id: int, text: str, images: list[str]) -> None:
        """Stream a reply, editing one message as it grows."""
        conversation_id = self.conversations.get(chat_id)
        if not conversation_id:
            conversation_id = self.store.ensure_conversation(f"tg{chat_id}")
            self.conversations[chat_id] = conversation_id

        await self.call(
            "sendChatAction", chat_id=chat_id, action="upload_photo" if images else "typing"
        )

        placeholder = await self.call("sendMessage", chat_id=chat_id, text="…")
        message_id = placeholder.get("message_id")

        answer = ""
        tools_used: list[str] = []
        last_edit = 0.0
        last_sent = ""
        loop = asyncio.get_event_loop()

        async def flush(force: bool = False) -> None:
            nonlocal last_edit, last_sent
            now = loop.time()
            if not force and now - last_edit < self.settings.telegram.edit_interval:
                return
            body = self.render(answer, tools_used)
            if not body or body == last_sent or not message_id:
                return
            last_edit, last_sent = now, body
            await self.call(
                "editMessageText",
                chat_id=chat_id,
                message_id=message_id,
                text=body[:MAX_MESSAGE],
                parse_mode="HTML",
                disable_web_page_preview=True,
            )

        async for event in self.agent.respond(
            conversation_id,
            text,
            images=images or None,
            persona=self.personas.get(chat_id) or self.settings.telegram.persona or None,
        ):
            if event.type == "token":
                answer += event.text
                await flush()
            elif event.type == "tool_start":
                tools_used.append(event.text)
                await flush(force=True)
                await self.call("sendChatAction", chat_id=chat_id, action="typing")
            elif event.type == "error":
                answer += f"\n\n⚠️ {event.text}"
                await flush(force=True)

        await flush(force=True)

        if not answer.strip() and message_id:
            await self.call(
                "editMessageText",
                chat_id=chat_id,
                message_id=message_id,
                text="(no reply — the model returned nothing)",
            )
        # Anything past Telegram's limit goes out as follow-up messages.
        rendered = self.render(answer, tools_used)
        for extra in _chunks(rendered[MAX_MESSAGE:]):
            await self.send(chat_id, extra)

    async def _send_task_result(self, chat_id: int, message: str) -> None:
        """Called by the notifier when a background task finishes."""
        await self.send(chat_id, to_telegram_html(message))

    def render(self, answer: str, tools: list[str]) -> str:
        body = to_telegram_html(answer)
        if tools:
            used = ", ".join(f"<code>{html.escape(name)}</code>" for name in dict.fromkeys(tools))
            body = f"<i>used {used}</i>\n\n{body}" if body else f"<i>using {used}…</i>"
        return body

    async def send(self, chat_id: int, text: str) -> None:
        for part in _chunks(text):
            await self.call(
                "sendMessage",
                chat_id=chat_id,
                text=part,
                parse_mode="HTML",
                disable_web_page_preview=True,
            )


def _chunks(text: str, size: int = MAX_MESSAGE) -> list[str]:
    """Split on line boundaries where possible so code blocks stay readable."""
    if not text:
        return []
    parts, current = [], ""
    for line in text.splitlines(keepends=True):
        if len(current) + len(line) > size:
            if current:
                parts.append(current)
            # A single line longer than the limit has to be cut hard.
            while len(line) > size:
                parts.append(line[:size])
                line = line[size:]
            current = line
        else:
            current += line
    if current:
        parts.append(current)
    return parts


_CODE_BLOCK = re.compile(r"```(\w*)\n?(.*?)```", re.DOTALL)
_INLINE_CODE = re.compile(r"`([^`\n]+)`")


def to_telegram_html(text: str) -> str:
    """Convert the model's markdown into the small HTML subset Telegram allows.

    Telegram supports b/i/u/s/code/pre/a and nothing else; an unknown tag makes
    the whole message fail to send, so everything else is flattened.
    """
    blocks: list[str] = []

    def stash_block(match: re.Match) -> str:
        language, code = match.group(1), match.group(2)
        attribute = f' class="language-{language}"' if language else ""
        blocks.append(f"<pre><code{attribute}>{html.escape(code.rstrip())}</code></pre>")
        return f"\x01{len(blocks) - 1}\x01"

    text = _CODE_BLOCK.sub(stash_block, text)

    inline: list[str] = []

    def stash_inline(match: re.Match) -> str:
        inline.append(f"<code>{html.escape(match.group(1))}</code>")
        return f"\x02{len(inline) - 1}\x02"

    text = _INLINE_CODE.sub(stash_inline, text)
    text = html.escape(text)

    # Headings have no Telegram equivalent; bold is the closest thing.
    text = re.sub(r"^#{1,6}\s*(.+)$", r"<b>\1</b>", text, flags=re.MULTILINE)
    text = re.sub(r"\*\*([^*\n]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![*\w])\*([^*\n]+)\*(?!\w)", r"<i>\1</i>", text)
    text = re.sub(r"(?<!_)_([^_\n]+)_(?!_)", r"<i>\1</i>", text)
    text = re.sub(r"~~([^~\n]+)~~", r"<s>\1</s>", text)
    text = re.sub(
        r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r'<a href="\2">\1</a>', text
    )
    text = re.sub(r"^\s*[-*+]\s+", "• ", text, flags=re.MULTILINE)

    for index, block in enumerate(inline):
        text = text.replace(f"\x02{index}\x02", block)
    for index, block in enumerate(blocks):
        text = text.replace(f"\x01{index}\x01", block)
    return text.strip()


async def run(settings: Settings) -> int:
    return await TelegramBridge(settings).run()
