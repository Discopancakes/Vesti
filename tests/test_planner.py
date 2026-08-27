"""Planning and verification."""

import pytest

from vesti.planner import Plan, Planner, _parse_steps, _parse_verdict, looks_multi_step

# ---- gating ------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "what time is it",
        "hey",
        "explain recursion",
        "what is the capital of France?",
    ],
)
def test_simple_requests_do_not_trigger_planning(text):
    assert looks_multi_step(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "research the top three vector databases and then write a comparison table",
        "1. pull the sales csv\n2. clean it\n3. plot revenue by month",
        "- find the bug\n- fix it\n- add a test",
    ],
)
def test_multi_step_requests_do_trigger_planning(text):
    assert looks_multi_step(text) is True


def test_plan_mode_never_and_always(settings):
    planner = Planner(settings, backend=None)
    multi = "research the options and then summarize them and also write it up"

    settings.agent.plan = "never"
    assert planner.should_plan(multi) is False

    settings.agent.plan = "always"
    assert planner.should_plan("hi") is True

    settings.agent.plan = "auto"
    assert planner.should_plan(multi) is True
    assert planner.should_plan("hi") is False


def test_images_never_plan(settings):
    settings.agent.plan = "always"
    assert Planner(settings, backend=None).should_plan("x", has_images=True) is False


# ---- plan parsing ------------------------------------------------------


def test_parse_steps_strips_numbering_and_bullets():
    assert _parse_steps("1. search for it\n2) read the page\n- write it up") == [
        "search for it",
        "read the page",
        "write it up",
    ]


def test_parse_steps_honours_no_plan():
    assert _parse_steps("NO_PLAN") == []


def test_parse_steps_drops_headers_and_caps_length():
    steps = _parse_steps("Here is the plan:\n" + "\n".join(f"{i}. step {i}" for i in range(1, 10)))
    assert "Here is the plan:" not in steps
    assert len(steps) == 6


def test_parse_steps_ignores_reasoning_blocks():
    steps = _parse_steps("<think>let me consider</think>1. do the thing\n2. check it")
    assert steps == ["do the thing", "check it"]


def test_plan_prompt_tells_the_model_not_to_narrate():
    prompt = Plan(steps=["a", "b"]).as_prompt()
    assert "1. a" in prompt and "2. b" in prompt
    assert "do not" in prompt.lower() or "Do not" in prompt


# ---- verdict parsing ---------------------------------------------------


def test_parse_verdict_pass():
    assert _parse_verdict('{"ok": true}').ok is True


def test_parse_verdict_fail_carries_the_reason():
    verdict = _parse_verdict('{"ok": false, "missing": "never ran the code"}')
    assert verdict.ok is False and "never ran" in verdict.missing


def test_parse_verdict_tolerates_surrounding_prose():
    verdict = _parse_verdict('Sure!\n{"ok": false, "missing": "no sources"}\nHope that helps')
    assert verdict.ok is False


def test_parse_verdict_handles_string_booleans():
    assert _parse_verdict('{"ok": "false", "missing": "x"}').ok is False
    assert _parse_verdict('{"ok": "true"}').ok is True


def test_unparseable_verdict_does_not_block_the_answer():
    """A confused checker must not hold a good answer hostage."""
    assert _parse_verdict("I think it's fine honestly").ok is True
    assert _parse_verdict("").ok is True


# ---- against a backend -------------------------------------------------


class FakeBackend:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    async def complete(self, messages, model=None, **kwargs):
        self.calls.append(messages)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


async def test_plan_round_trip(settings):
    planner = Planner(settings, FakeBackend("1. search\n2. summarize"))
    plan = await planner.plan("research and summarize the thing")
    assert plan.steps == ["search", "summarize"]
    assert bool(plan) is True


async def test_plan_failure_is_not_fatal(settings):
    planner = Planner(settings, FakeBackend(RuntimeError("model down")))
    assert (await planner.plan("do stuff")).steps == []


async def test_verify_failure_is_not_fatal(settings):
    """If the checker is unreachable the answer still stands."""
    planner = Planner(settings, FakeBackend(RuntimeError("model down")))
    assert (await planner.verify("q", "a", tools_used=[])).ok is True


async def test_verify_flags_an_empty_answer_without_calling_the_model(settings):
    backend = FakeBackend('{"ok": true}')
    verdict = await Planner(settings, backend).verify("q", "   ", tools_used=[])
    assert verdict.ok is False
    assert backend.calls == []


async def test_verify_sees_the_request_answer_and_tools(settings):
    backend = FakeBackend('{"ok": true}')
    await Planner(settings, backend).verify(
        "find the price", "it is $5", tools_used=["web_search"]
    )
    sent = backend.calls[0][-1]["content"]
    assert "find the price" in sent and "it is $5" in sent and "web_search" in sent


def test_a_short_bulleted_list_still_plans():
    """An explicit list beats the length gate."""
    assert looks_multi_step("- fix\n- test") is True


def test_a_single_bullet_is_not_a_plan():
    assert looks_multi_step("- just do this one thing") is False
