"""Model routing: send each task to the best local model for that task.

You rarely have one model that is best at everything. A 32B coder writes better
code than a general 70B; a reasoning model solves the maths problem the chat
model fumbles; a 3B answers "what time is it" instantly while a 70B makes you
wait. This module looks at what you actually have installed, works out what the
incoming request needs, and picks accordingly.

Routing is deliberately cheap and deterministic by default -- keyword and shape
heuristics, no extra model call on the critical path. Set `router.use_llm` to
have an ambiguous request classified by the fast model instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# Task categories a request can be routed to.
CATEGORIES = ("code", "reasoning", "vision", "research", "fast", "general")

# Capability scores per model family, 0-10, on the categories that matter.
# Anything unmatched falls back to a middling generalist score.
FAMILIES: dict[str, dict[str, float]] = {
    # --- code specialists ---
    "qwen2.5-coder":  {"code": 10, "reasoning": 6, "general": 6},
    "qwen3-coder":    {"code": 10, "reasoning": 7, "general": 7},
    "deepseek-coder": {"code": 9.5, "reasoning": 6, "general": 5},
    "codestral":      {"code": 9, "reasoning": 6, "general": 6},
    "devstral":       {"code": 9, "reasoning": 6.5, "general": 6.5},
    "codellama":      {"code": 8, "reasoning": 5, "general": 5},
    "starcoder":      {"code": 8, "reasoning": 4.5, "general": 4},
    "codegemma":      {"code": 7.5, "reasoning": 5, "general": 5},
    # --- reasoning specialists ---
    "deepseek-r1":    {"reasoning": 10, "code": 8, "general": 7},
    "qwq":            {"reasoning": 9.5, "code": 7.5, "general": 6.5},
    "magistral":      {"reasoning": 9, "code": 7, "general": 7},
    "marco-o1":       {"reasoning": 8.5, "code": 6, "general": 6},
    "phi4-reasoning": {"reasoning": 8.5, "code": 7, "general": 6.5},
    # --- vision ---
    "qwen2.5vl":      {"vision": 9.5, "general": 7},
    "qwen2-vl":       {"vision": 9, "general": 6.5},
    "llama3.2-vision": {"vision": 8.5, "general": 7},
    "minicpm-v":      {"vision": 8.5, "general": 6},
    "llava":          {"vision": 7.5, "general": 5.5},
    "bakllava":       {"vision": 7, "general": 5.5},
    "moondream":      {"vision": 6.5, "general": 4},
    "gemma3":         {"vision": 8, "general": 8, "code": 7, "reasoning": 7},
    # --- strong generalists ---
    "llama3.3":       {"general": 9, "code": 7.5, "reasoning": 7.5, "research": 8.5},
    "llama3.1":       {"general": 8.5, "code": 7, "reasoning": 7, "research": 8},
    "llama3":         {"general": 8, "code": 6.5, "reasoning": 6.5, "research": 7.5},
    "qwen3":          {"general": 9, "code": 8.5, "reasoning": 8.5, "research": 8.5},
    "qwen2.5":        {"general": 8.5, "code": 8, "reasoning": 7.5, "research": 8},
    "mixtral":        {"general": 8, "code": 7, "reasoning": 7, "research": 7.5},
    "mistral":        {"general": 7.5, "code": 6.5, "reasoning": 6.5, "research": 7},
    "command-r":      {"general": 8, "research": 9.5, "code": 6.5, "reasoning": 7},
    "hermes":         {"general": 8, "code": 7.5, "reasoning": 7.5, "research": 8},
    "gpt-oss":        {"general": 8.5, "code": 8, "reasoning": 8.5, "research": 8},
    "gemma2":         {"general": 7.5, "code": 6, "reasoning": 6.5, "research": 7},
    "phi4":           {"general": 7.5, "code": 7, "reasoning": 7.5},
    "phi3":           {"general": 6.5, "code": 6, "reasoning": 6},
    "olmo":           {"general": 6.5, "code": 5.5, "reasoning": 5.5},
    "granite":        {"general": 7, "code": 7.5, "reasoning": 6.5},
    "dolphin":        {"general": 7.5, "code": 7, "reasoning": 7},
}

# Models that exist only to embed; never route chat to them.
EMBED_HINTS = ("embed", "bge-", "e5-", "all-minilm", "gte-")

DEFAULT_SCORES = {"general": 6.0, "code": 5.0, "reasoning": 5.0, "research": 6.0, "vision": 0.0}

# --- task classification ------------------------------------------------

CODE_SIGNALS = re.compile(
    r"\b(code|coding|program|programming|function|class|method|variable|bug|debug|"
    r"refactor|compile|syntax|api|regex|sql|query|script|typescript|javascript|python|"
    r"rust|golang|java|c\+\+|css|html|react|django|flask|numpy|docker|kubernetes|git|"
    r"stack ?trace|traceback|exception|unit test|pytest|npm|pip|cargo)\b",
    re.IGNORECASE,
)
REASONING_SIGNALS = re.compile(
    r"\b(prove|proof|solve|derive|calculate|equation|theorem|logic|puzzle|riddle|"
    r"step by step|reason|why does|how many|probability|integral|derivative|optimi[sz]e|"
    r"algorithm complexity|big-?o|think through|work out|figure out)\b",
    re.IGNORECASE,
)
RESEARCH_SIGNALS = re.compile(
    r"\b(search|look up|google|latest|current|recent|news|today|yesterday|this week|"
    r"who is|what happened|price of|release[ds]?|announce[ds]?|202[4-9]|update on)\b",
    re.IGNORECASE,
)
# Short, closed questions that a small model handles instantly.
TRIVIAL_SIGNALS = re.compile(
    r"^\s*(hi|hey|hello|yo|thanks|thank you|ok|okay|cool|nice|lol|sup|good morning|"
    r"good night|bye|yes|no|sure)\b[\s!.?]*$",
    re.IGNORECASE,
)


@dataclass
class ModelProfile:
    """One installed model, scored for routing."""

    name: str
    params: float = 0.0            # billions, parsed from the tag
    scores: dict[str, float] = field(default_factory=dict)
    family: str = ""

    # Capabilities a model either has or does not; never inferred from a
    # general-purpose score. Handing an image to a text-only model wastes a
    # turn and produces a confident hallucination about a picture it cannot see.
    STRICT = ("vision",)

    def score_for(self, category: str) -> float:
        base = self.scores.get(category)
        if base is None:
            if category in self.STRICT:
                return 0.0
            # A model with no rating in this category is a weak generalist for it.
            base = self.scores.get("general", DEFAULT_SCORES["general"]) * 0.7
        if base <= 0:
            return 0.0
        # Bigger helps, with diminishing returns: 7B -> +0.84, 70B -> +1.7.
        from math import log10

        return base + (log10(max(self.params, 1.0)) if self.params else 0.0)


def parse_params(name: str) -> float:
    """Pull a parameter count out of a model tag, in billions."""
    lowered = name.lower()
    # Mixture-of-experts tags like 8x7b: total params is what loads into RAM.
    moe = re.search(r"(\d+)\s*x\s*(\d+(?:\.\d+)?)\s*b\b", lowered)
    if moe:
        return float(moe.group(1)) * float(moe.group(2))
    match = re.search(r"(\d+(?:\.\d+)?)\s*b\b", lowered)
    if match:
        return float(match.group(1))
    match = re.search(r"(\d+(?:\.\d+)?)\s*m\b", lowered)
    if match:
        return float(match.group(1)) / 1000
    return 0.0


def profile_model(name: str) -> ModelProfile | None:
    """Score an installed model. Returns None for embedding-only models."""
    lowered = name.lower()
    if any(hint in lowered for hint in EMBED_HINTS):
        return None

    # Longest family key wins, so qwen2.5-coder beats qwen2.5.
    matches = sorted(
        (key for key in FAMILIES if key in lowered), key=len, reverse=True
    )
    family = matches[0] if matches else ""
    scores = dict(FAMILIES.get(family, DEFAULT_SCORES))
    return ModelProfile(
        name=name, params=parse_params(name), scores=scores, family=family
    )


def classify(text: str, *, has_images: bool = False, tools_used: list[str] | None = None) -> str:
    """Work out what kind of task this is. Cheap, deterministic, no model call."""
    if has_images:
        return "vision"
    stripped = text.strip()
    if not stripped:
        return "general"
    if TRIVIAL_SIGNALS.match(stripped):
        return "fast"

    # Fenced code or a traceback in the prompt is a strong code signal.
    if "```" in text or "Traceback (most recent call last)" in text:
        return "code"

    votes = {
        "code": len(CODE_SIGNALS.findall(text)),
        "reasoning": len(REASONING_SIGNALS.findall(text)),
        "research": len(RESEARCH_SIGNALS.findall(text)),
    }
    best = max(votes, key=lambda key: votes[key])
    if votes[best] > 0:
        return best
    # Only now does brevity mean "trivial": a short request that named no
    # subject at all ("hm?", "go on") is chat, but "write code" is not.
    return "fast" if len(stripped) < 12 else "general"


class Router:
    """Chooses a model per request from what is installed locally."""

    def __init__(self, settings: Any, backend: Any, store: Any = None):
        self.settings = settings
        self.backend = backend
        # Optional: lets routing learn from thumbs up/down over time.
        self.store = store
        self.profiles: list[ModelProfile] = []
        self._loaded = False

    async def refresh(self) -> None:
        """Ask the backend what is installed and score each model."""
        try:
            names = await self.backend.list_models()
        except Exception:
            self.profiles = []
            self._loaded = False
            return
        self.profiles = [p for p in (profile_model(name) for name in names) if p]
        self._loaded = True

    async def ready(self) -> None:
        """Ensure the installed-model list is loaded before picking.

        `route()` does this itself; callers that use `pick()` directly must ask,
        or they get the configured default no matter what is installed.
        """
        if not self._loaded:
            await self.refresh()

    def pick(self, category: str) -> str | None:
        """Best installed model for a category, or None if nothing fits."""
        overrides = getattr(self.settings.router, "prefer", {}) or {}
        if overrides.get(category):
            return overrides[category]

        # Honour a configured model only when it is actually installed --
        # routing to a model that was never pulled is worse than not routing.
        for role in ("fast", "vision"):
            configured = getattr(self.settings.models, role, "")
            if category == role and configured and (
                not self._loaded or self._installed(configured)
            ):
                return configured
        if not self.profiles:
            return None

        if category == "fast":
            # Smallest capable model wins; speed is the whole point.
            usable = [p for p in self.profiles if p.score_for("general") > 0]
            if not usable:
                return None
            return min(usable, key=lambda p: (p.params or 999)).name

        adjustments = self._feedback_adjustments(category)
        ranked = sorted(
            self.profiles,
            key=lambda p: p.score_for(category) + adjustments.get(p.name, 0.0),
            reverse=True,
        )
        best = ranked[0]
        return best.name if best.score_for(category) > 0 else None

    def _feedback_adjustments(self, category: str) -> dict[str, float]:
        """Nudge scores by how this model has actually performed for you.

        Bounded to +/-1.0 so a couple of votes tilt a close call without
        overriding a genuine capability gap, and so one bad day for a model
        cannot exile it permanently.
        """
        if self.store is None:
            return {}
        try:
            scores = self.store.model_scores()
        except Exception:
            return {}
        adjustments: dict[str, float] = {}
        for (seen_category, model), counts in scores.items():
            if seen_category != category:
                continue
            total = counts["up"] + counts["down"]
            if total < 2:
                continue  # too little signal to act on
            ratio = (counts["up"] - counts["down"]) / total
            adjustments[model] = max(-1.0, min(1.0, ratio))
        return adjustments

    def _installed(self, name: str) -> bool:
        base = name.split(":")[0]
        return any(p.name == name or p.name.split(":")[0] == base for p in self.profiles)

    async def route(
        self, text: str, *, has_images: bool = False
    ) -> tuple[str, str, str]:
        """Return (model, category, why) for this request."""
        default = self.settings.models.vision if has_images else self.settings.models.chat
        if not getattr(self.settings.router, "enabled", False):
            return default, "general", "routing disabled"

        if not self._loaded:
            await self.refresh()

        category = classify(text, has_images=has_images)
        if getattr(self.settings.router, "use_llm", False) and category == "general":
            category = await self._classify_with_model(text) or category

        chosen = self.pick(category)
        if not chosen:
            return default, category, f"{category}: nothing installed, using default"
        if chosen == default:
            return chosen, category, f"{category}: default is already the best fit"
        return chosen, category, f"{category}: picked {chosen}"

    async def _classify_with_model(self, text: str) -> str | None:
        """Ask the fast model to categorise an ambiguous request."""
        try:
            raw = await self.backend.complete(
                [
                    {
                        "role": "system",
                        "content": "Classify the user's request into exactly one word "
                        f"from this list: {', '.join(CATEGORIES)}. Reply with the word only.",
                    },
                    {"role": "user", "content": text[:800]},
                ],
                model=self.settings.models.fast,
                temperature=0.0,
                max_tokens=8,
            )
        except Exception:
            return None
        answer = raw.strip().lower().split()[0] if raw.strip() else ""
        return answer if answer in CATEGORIES else None

    def explain(self) -> list[dict[str, Any]]:
        """What the router would choose for each category. Used by `vesti models`."""
        return [
            {"category": category, "model": self.pick(category) or "(none installed)"}
            for category in CATEGORIES
        ]
