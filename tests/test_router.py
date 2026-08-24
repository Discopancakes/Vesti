"""Model routing and plugin loading."""

import pytest

from vesti.router import Router, classify, parse_params, profile_model

# ---- parsing -----------------------------------------------------------


@pytest.mark.parametrize(
    "name,expected",
    [
        ("qwen2.5:14b-instruct", 14.0),
        ("llama3.3:70b", 70.0),
        ("qwen2.5-coder:1.5b", 1.5),
        ("mixtral:8x7b", 56.0),          # MoE: total loaded params
        ("moondream:1.8b", 1.8),
        ("granite3-moe:400m", 0.4),
        ("some-model:latest", 0.0),
    ],
)
def test_parse_params(name, expected):
    assert parse_params(name) == expected


def test_embedding_models_are_never_routed_to():
    for name in ("nomic-embed-text", "mxbai-embed-large", "all-minilm:l6"):
        assert profile_model(name) is None


def test_longest_family_match_wins():
    """qwen2.5-coder must not be scored as plain qwen2.5."""
    coder = profile_model("qwen2.5-coder:32b")
    general = profile_model("qwen2.5:32b")
    assert coder.family == "qwen2.5-coder"
    assert general.family == "qwen2.5"
    assert coder.score_for("code") > general.score_for("code")


def test_unknown_model_gets_generalist_defaults():
    profile = profile_model("some-exotic-finetune:13b")
    assert profile is not None
    assert profile.score_for("general") > 0


def test_bigger_model_scores_higher_within_a_family():
    assert profile_model("llama3.1:70b").score_for("general") > \
           profile_model("llama3.1:8b").score_for("general")


# ---- classification ----------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("write a python function to reverse a linked list", "code"),
        ("why does this raise a TypeError in my django view?", "code"),
        ("prove that the square root of 2 is irrational", "reasoning"),
        ("what's the probability of three heads in a row", "reasoning"),
        ("what's the latest news on the fed rate", "research"),
        ("search for the current price of ethereum", "research"),
        ("hey", "fast"),
        ("thanks!", "fast"),
        ("tell me a story about a lighthouse keeper", "general"),
    ],
)
def test_classify(text, expected):
    assert classify(text) == expected


def test_images_always_route_to_vision():
    assert classify("what is this", has_images=True) == "vision"
    assert classify("write code", has_images=True) == "vision"


def test_a_fenced_code_block_is_a_code_signal():
    assert classify("what does this do?\n```\nfor i in x: pass\n```") == "code"


def test_a_traceback_is_a_code_signal():
    assert classify("help\nTraceback (most recent call last):\n  File x") == "code"


def test_empty_input_is_general():
    assert classify("   ") == "general"


# ---- routing -----------------------------------------------------------


class FakeBackend:
    def __init__(self, models):
        self.models = models

    async def list_models(self):
        return list(self.models)

    async def complete(self, *a, **k):
        return "reasoning"


def make_router(settings, models, **router_opts):
    for key, value in router_opts.items():
        setattr(settings.router, key, value)
    settings.router.enabled = router_opts.get("enabled", True)
    return Router(settings, FakeBackend(models))


LIBRARY = [
    "llama3.1:8b",
    "qwen2.5-coder:32b",
    "deepseek-r1:14b",
    "qwen2.5vl:7b",
    "llama3.2:3b",
    "nomic-embed-text",
    "command-r:35b",
]


async def test_code_goes_to_the_coder(settings):
    router = make_router(settings, LIBRARY)
    model, category, _ = await router.route("refactor this python function")
    assert category == "code"
    assert model == "qwen2.5-coder:32b"


async def test_maths_goes_to_the_reasoning_model(settings):
    router = make_router(settings, LIBRARY)
    model, category, _ = await router.route("prove there are infinitely many primes")
    assert category == "reasoning"
    assert model == "deepseek-r1:14b"


async def test_images_go_to_the_vision_model(settings):
    settings.models.vision = "qwen2.5vl:7b"
    router = make_router(settings, LIBRARY)
    model, category, _ = await router.route("what is this", has_images=True)
    assert category == "vision" and model == "qwen2.5vl:7b"


async def test_research_prefers_a_research_strong_model(settings):
    router = make_router(settings, LIBRARY)
    model, category, _ = await router.route("what's the latest news on AI regulation")
    assert category == "research"
    assert model == "command-r:35b"


async def test_trivial_input_goes_to_the_smallest_model(settings):
    settings.models.fast = ""      # force it to choose from what is installed
    router = make_router(settings, LIBRARY)
    model, category, _ = await router.route("hey")
    assert category == "fast"
    assert model == "llama3.2:3b"


async def test_explicit_preference_overrides_scoring(settings):
    router = make_router(settings, LIBRARY, prefer={"code": "codellama:70b"})
    model, _, _ = await router.route("write a python function")
    assert model == "codellama:70b"


async def test_disabled_router_always_uses_the_default(settings):
    settings.models.chat = "my-default:8b"
    router = make_router(settings, LIBRARY, enabled=False)
    model, _, why = await router.route("write a python function")
    assert model == "my-default:8b" and "disabled" in why


async def test_falls_back_to_default_when_nothing_is_installed(settings):
    settings.models.chat = "my-default:8b"
    router = make_router(settings, [])
    model, _, why = await router.route("write a python function")
    assert model == "my-default:8b"
    assert "nothing installed" in why


async def test_backend_that_cannot_be_reached_does_not_break_routing(settings):
    class Dead:
        async def list_models(self):
            raise ConnectionError("no daemon")

    settings.models.chat = "my-default:8b"
    settings.router.enabled = True
    router = Router(settings, Dead())
    model, _, _ = await router.route("write code")
    assert model == "my-default:8b"


async def test_configured_model_that_is_not_installed_is_not_used(settings):
    """Routing to a model that was never pulled is worse than not routing."""
    settings.models.fast = "phi3:mini"       # not in LIBRARY
    router = make_router(settings, LIBRARY)
    model, _, _ = await router.route("hey")
    assert model != "phi3:mini"
    assert model in LIBRARY


async def test_explain_covers_every_category(settings):
    router = make_router(settings, LIBRARY)
    await router.refresh()
    rows = router.explain()
    assert {row["category"] for row in rows} >= {"code", "reasoning", "vision", "fast"}
    assert all(row["model"] for row in rows)


def test_a_short_request_with_a_real_signal_is_not_treated_as_chat():
    """Brevity alone must not downgrade a genuine task to the smallest model."""
    assert classify("write code") == "code"
    assert classify("solve this") == "reasoning"
    assert classify("hm?") == "fast"


def test_vision_is_never_inferred_from_a_general_score():
    """A text-only model must score zero for vision, not a scaled-down guess."""
    assert profile_model("qwen2.5:14b-instruct").score_for("vision") == 0.0
    assert profile_model("llama3.1:70b").score_for("vision") == 0.0
    assert profile_model("qwen2.5vl:7b").score_for("vision") > 0


async def test_no_vision_model_installed_falls_back_to_the_configured_one(settings):
    """Better to try the configured vision model than to ask a blind one."""
    settings.models.vision = "llava:13b"
    router = make_router(settings, ["llama3.1:8b", "qwen2.5-coder:32b"])
    model, category, _ = await router.route("what is this", has_images=True)
    assert category == "vision"
    assert model == "llava:13b"
