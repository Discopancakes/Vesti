"""Background tasks.

Without this, every answer has to finish inside one HTTP request, so "research
the competitive landscape and write it up" either times out or leaves you
watching a spinner. Here a long request is queued, worked on across as many
tool rounds as it needs, and the result is pushed back to you when it lands --
by Telegram, by a browser notification, or just waiting in the task list.

The queue is a table in the same SQLite file as everything else, so a restart
resumes rather than forgets: tasks left `running` by a crash are requeued at
startup.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("vesti.tasks")

Notifier = Callable[[dict[str, Any]], Awaitable[None]]


@dataclass
class TaskRunner:
    """Runs queued tasks one at a time against the agent.

    Serial by design: a home machine has one GPU, and two agents fighting over
    it makes both slower. `concurrency` is there if you have the hardware.
    """

    settings: Any
    store: Any
    agent: Any
    concurrency: int = 1

    _notifiers: list[Notifier] = field(default_factory=list)
    _workers: list[asyncio.Task] = field(default_factory=list)
    _wake: asyncio.Event = field(default_factory=asyncio.Event)
    _running: bool = False
    # Live progress for tasks currently being worked, keyed by task id.
    progress: dict[str, list[str]] = field(default_factory=dict)

    def subscribe(self, notifier: Notifier) -> None:
        """Register somewhere to deliver finished work (Telegram, web push...)."""
        self._notifiers.append(notifier)

    # ---- lifecycle -----------------------------------------------------

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        requeued = self.store.requeue_running()
        if requeued:
            log.info("requeued %d task(s) interrupted by a restart", requeued)
        self._workers = [
            asyncio.create_task(self._worker(i)) for i in range(max(1, self.concurrency))
        ]
        self._wake.set()

    async def stop(self) -> None:
        self._running = False
        self._wake.set()
        for worker in self._workers:
            worker.cancel()
        for worker in self._workers:
            try:
                await worker
            except (asyncio.CancelledError, Exception):
                pass
        self._workers.clear()

    # ---- submission ----------------------------------------------------

    def submit(
        self,
        prompt: str,
        *,
        conversation_id: str = "",
        origin: str = "",
        persona: str = "",
    ) -> str:
        task_id = self.store.create_task(
            prompt,
            conversation_id=conversation_id,
            origin=origin,
            persona=persona,
        )
        self._wake.set()
        return task_id

    def cancel(self, task_id: str) -> bool:
        return self.store.cancel_task(task_id)

    # ---- the loop ------------------------------------------------------

    async def _worker(self, index: int) -> None:
        while self._running:
            task = self.store.claim_task()
            if task is None:
                # Nothing to do: sleep until submit() wakes us, with a slow
                # poll as a backstop for tasks queued by another process.
                self._wake.clear()
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=5.0)
                except asyncio.TimeoutError:
                    pass
                continue
            try:
                await self._run(task)
            except asyncio.CancelledError:
                # Put it back so a shutdown mid-task doesn't lose the work.
                self.store.db.execute(
                    "UPDATE tasks SET status = 'queued' WHERE id = ?", (task["id"],)
                )
                self.store.db.commit()
                raise
            except Exception as exc:
                log.exception("task %s crashed", task["id"])
                self.store.finish_task(task["id"], error=f"{type(exc).__name__}: {exc}")

    async def _run(self, task: dict[str, Any]) -> None:
        task_id = task["id"]
        started = time.monotonic()
        answer: list[str] = []
        steps: list[str] = []
        self.progress[task_id] = steps

        conversation_id = task["conversation_id"] or self.store.create_conversation(
            title=task["prompt"][:60] or "Background task"
        )

        try:
            async for event in self.agent.respond(
                conversation_id,
                task["prompt"],
                persona=task["persona"] or None,
            ):
                if event.type == "token":
                    answer.append(event.text)
                elif event.type == "tool_start":
                    steps.append(f"tool: {event.text}")
                elif event.type == "plan":
                    steps.append("planned: " + " / ".join(event.data.get("steps", [])))
                elif event.type == "verify":
                    steps.append(f"revised: {event.text[:120]}")
                elif event.type == "error":
                    steps.append(f"error: {event.text[:200]}")

                # A cancel from the API takes effect at the next event.
                current = self.store.get_task(task_id)
                if current and current["status"] == "cancelled":
                    self.progress.pop(task_id, None)
                    return
        finally:
            self.progress.pop(task_id, None)

        text = "".join(answer).strip()
        elapsed = time.monotonic() - started
        error = "" if text else "the model produced no answer"
        self.store.finish_task(
            task_id,
            result=text,
            error=error,
            steps=json.dumps(steps),
        )

        finished = self.store.get_task(task_id)
        finished["elapsed"] = round(elapsed, 1)
        finished["conversation_id"] = conversation_id
        await self._notify(finished)

    async def _notify(self, task: dict[str, Any]) -> None:
        """Deliver the result everywhere that is listening. Never fatal."""
        for notifier in self._notifiers:
            try:
                await notifier(task)
            except Exception:
                log.exception("notifier failed for task %s", task["id"])
        self.store.mark_notified(task["id"])


# ---- deciding what belongs in the background ---------------------------

# Phrases that mean "go away and do this", rather than "answer me now".
DEFER_HINTS = (
    "in the background",
    "take your time",
    "when you're done",
    "when you are done",
    "let me know when",
    "ping me",
    "report back",
    "and tell me later",
    "work on this",
)


def wants_background(text: str) -> bool:
    """True when the user explicitly asked for this to be done asynchronously."""
    lowered = text.lower()
    return any(hint in lowered for hint in DEFER_HINTS)


def format_result(task: dict[str, Any], *, limit: int = 3500) -> str:
    """Render a finished task for a chat message."""
    header = f"Finished: {task['prompt'][:120]}"
    if task.get("error"):
        return f"{header}\n\nIt failed: {task['error']}"
    body = task.get("result", "")
    if len(body) > limit:
        body = body[:limit] + "\n\n[truncated - see the full result in the app]"
    elapsed = task.get("elapsed")
    footer = f"\n\n({elapsed}s)" if elapsed else ""
    return f"{header}\n\n{body}{footer}"
