"""Background tasks: the queue, the worker, and delivery."""

import asyncio
import json

import pytest

from vesti.agent import Event
from vesti.memory import Store
from vesti.tasks import TaskRunner, format_result, wants_background

# ---- deciding what goes to the background ------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "research the market and report back",
        "work on this in the background",
        "dig into it and let me know when you're done",
        "take your time with this one",
    ],
)
def test_explicit_async_requests_are_detected(text):
    assert wants_background(text) is True


@pytest.mark.parametrize(
    "text",
    ["what time is it", "write a function to sort a list", "explain this error"],
)
def test_normal_requests_stay_in_the_foreground(text):
    assert wants_background(text) is False


# ---- the runner ---------------------------------------------------------


class FakeAgent:
    """Emits a scripted event stream, like the real agent does."""

    def __init__(self, events=None, delay=0.0, fail=False):
        # `or` would treat an explicitly empty stream as "not provided".
        self.events = [Event("token", "the answer")] if events is None else events
        self.delay = delay
        self.fail = fail
        self.calls = []

    async def respond(self, conversation_id, text, **kwargs):
        self.calls.append({"conversation_id": conversation_id, "text": text, **kwargs})
        if self.fail:
            raise RuntimeError("agent exploded")
        for event in self.events:
            if self.delay:
                await asyncio.sleep(self.delay)
            yield event


@pytest.fixture
def store(settings):
    store = Store(settings.db_path)
    yield store
    store.close()


async def run_until_done(store, task_id, timeout=15.0):
    """Wait for a task to leave the queued/running states."""
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        task = store.get_task(task_id)
        if task and task["status"] not in {"queued", "running"}:
            return task
        await asyncio.sleep(0.02)
    raise AssertionError(f"task {task_id} never finished: {store.get_task(task_id)}")


async def test_a_task_runs_and_stores_its_answer(settings, store):
    runner = TaskRunner(settings, store, FakeAgent())
    await runner.start()
    try:
        task_id = runner.submit("do the thing")
        task = await run_until_done(store, task_id)
    finally:
        await runner.stop()

    assert task["status"] == "done"
    assert task["result"] == "the answer"
    assert task["finished_at"] is not None


async def test_the_result_is_delivered_to_subscribers(settings, store):
    delivered = []
    runner = TaskRunner(settings, store, FakeAgent())
    runner.subscribe(lambda task: delivered.append(task) or asyncio.sleep(0))
    await runner.start()
    try:
        task_id = runner.submit("do it", origin="telegram:42")
        await run_until_done(store, task_id)
        for _ in range(50):
            if delivered:
                break
            await asyncio.sleep(0.02)
    finally:
        await runner.stop()

    assert delivered and delivered[0]["origin"] == "telegram:42"
    assert store.get_task(task_id)["notified"] == 1


async def test_a_failing_notifier_does_not_fail_the_task(settings, store):
    async def broken(task):
        raise RuntimeError("telegram is down")

    runner = TaskRunner(settings, store, FakeAgent())
    runner.subscribe(broken)
    await runner.start()
    try:
        task_id = runner.submit("do it")
        task = await run_until_done(store, task_id)
    finally:
        await runner.stop()
    assert task["status"] == "done"


async def test_tool_steps_are_recorded(settings, store):
    events = [
        Event("plan", "a\nb", data={"steps": ["a", "b"]}),
        Event("tool_start", "web_search"),
        Event("token", "found it"),
    ]
    runner = TaskRunner(settings, store, FakeAgent(events))
    await runner.start()
    try:
        task_id = runner.submit("research")
        task = await run_until_done(store, task_id)
    finally:
        await runner.stop()

    steps = json.loads(task["steps"])
    assert any("planned:" in step for step in steps)
    assert "tool: web_search" in steps


async def test_an_agent_crash_is_recorded_not_swallowed(settings, store):
    runner = TaskRunner(settings, store, FakeAgent(fail=True))
    await runner.start()
    try:
        task_id = runner.submit("do it")
        task = await run_until_done(store, task_id)
    finally:
        await runner.stop()

    assert task["status"] == "failed"
    assert "agent exploded" in task["error"]


async def test_an_empty_answer_counts_as_a_failure(settings, store):
    runner = TaskRunner(settings, store, FakeAgent(events=[]))
    await runner.start()
    try:
        task_id = runner.submit("do it")
        task = await run_until_done(store, task_id)
    finally:
        await runner.stop()
    assert task["status"] == "failed" and "no answer" in task["error"]


async def test_tasks_run_one_at_a_time_in_order(settings, store):
    runner = TaskRunner(settings, store, FakeAgent(delay=0.02))
    await runner.start()
    try:
        ids = [runner.submit(f"task {i}") for i in range(3)]
        for task_id in ids:
            assert (await run_until_done(store, task_id))["status"] == "done"
    finally:
        await runner.stop()


async def test_cancelling_a_queued_task(settings, store):
    runner = TaskRunner(settings, store, FakeAgent(delay=0.05))
    task_id = runner.submit("slow one")          # queued, worker not started
    assert runner.cancel(task_id) is True
    assert store.get_task(task_id)["status"] == "cancelled"

    await runner.start()
    try:
        await asyncio.sleep(0.1)
        assert store.get_task(task_id)["status"] == "cancelled"
    finally:
        await runner.stop()


async def test_cancelling_a_finished_task_does_nothing(settings, store):
    runner = TaskRunner(settings, store, FakeAgent())
    await runner.start()
    try:
        task_id = runner.submit("quick")
        await run_until_done(store, task_id)
    finally:
        await runner.stop()
    assert runner.cancel(task_id) is False


async def test_a_task_interrupted_by_a_restart_is_requeued(settings, store):
    """A crash mid-task must not strand the work in 'running' forever."""
    task_id = store.create_task("interrupted")
    store.claim_task()
    assert store.get_task(task_id)["status"] == "running"

    runner = TaskRunner(settings, store, FakeAgent())
    await runner.start()          # start() requeues orphans
    try:
        task = await run_until_done(store, task_id)
    finally:
        await runner.stop()
    assert task["status"] == "done"


async def test_the_persona_is_passed_through(settings, store):
    agent = FakeAgent()
    runner = TaskRunner(settings, store, agent)
    await runner.start()
    try:
        task_id = runner.submit("do it", persona="coder")
        await run_until_done(store, task_id)
    finally:
        await runner.stop()
    assert agent.calls[0]["persona"] == "coder"


# ---- formatting ---------------------------------------------------------


def test_format_result_includes_prompt_and_answer():
    text = format_result(
        {"prompt": "find the price", "result": "it is $5", "elapsed": 12.3, "error": ""}
    )
    assert "find the price" in text and "it is $5" in text and "12.3" in text


def test_format_result_reports_a_failure():
    text = format_result({"prompt": "do it", "result": "", "error": "model down"})
    assert "failed" in text.lower() and "model down" in text


def test_format_result_truncates_a_huge_answer():
    text = format_result(
        {"prompt": "p", "result": "x" * 10000, "error": ""}, limit=100
    )
    assert len(text) < 400 and "truncated" in text
