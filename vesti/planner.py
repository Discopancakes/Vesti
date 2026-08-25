"""Planning and verification.

A react-per-turn loop stops as soon as the model stops asking for tools, which
local models do early and confidently. Two additions push back on that:

* **Plan** -- for a request that clearly has several parts, get an explicit
  checklist first and put it in front of the model while it works.
* **Verify** -- before the answer is final, ask a fresh pass whether the
  original request was actually satisfied. If not, the critique goes back in
  and the model gets another round.

Both are gated so a one-line question does not pay for them: planning only
triggers on requests that look multi-step, and verification only runs when
there was a plan or the model used tools.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

# Signals that a request has more than one part to it.
MULTI_STEP = re.compile(
    r"\b(and then|after that|then |also |additionally|finally|"
    r"step by step|first.{0,40}\bthen\b|"
    r"compare|summari[sz]e .{0,40}\band\b|research|investigate|"
    r"build|implement|refactor|migrate|set up|write .{0,30}\band\b)\b",
    re.IGNORECASE,
)
# An explicit list in the prompt is the strongest signal of all.
ENUMERATED = re.compile(r"^\s*(?:\d+[.)]|[-*+])\s+\S", re.MULTILINE)

PLAN_PROMPT = """Break the user's request into the smallest set of concrete steps that \
would complete it. Rules:
- Between 2 and 6 steps. If it genuinely needs only one, reply with exactly: NO_PLAN
- Each step is one short imperative line, something you can actually do with the \
tools available (search, fetch a page, run python, read/write files, recall memory).
- No preamble, no numbering, no commentary. One step per line."""

VERIFY_PROMPT = """You are checking another assistant's work, strictly.

Decide whether the ANSWER actually satisfies the REQUEST. Be concrete: a plausible \
sounding answer that skipped part of the request, invented a fact it never looked up, \
or claimed code works without running it, does NOT pass.

Reply with a single JSON object and nothing else:
{"ok": true}
or
{"ok": false, "missing": "<one sentence on what is missing or wrong>"}"""


@dataclass
class Plan:
    steps: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.steps)

    def as_prompt(self) -> str:
        lines = "\n".join(f"{i}. {step}" for i, step in enumerate(self.steps, 1))
        return (
            "You planned these steps for the user's request:\n"
            f"{lines}\n"
            "Work through them with your tools. Do not narrate the plan back to the "
            "user or announce which step you are on -- just do the work and give the "
            "final answer. If a step turns out to be unnecessary, skip it."
        )


@dataclass
class Verdict:
    ok: bool = True
    missing: str = ""


def looks_multi_step(text: str) -> bool:
    """Cheap gate so simple questions never pay for planning."""
    stripped = text.strip()
    # An explicit list of two or more items is the strongest signal there is,
    # and it beats the length gate -- "- find the bug\n- fix it\n- add a test"
    # is short but unambiguously multi-step.
    if len(ENUMERATED.findall(stripped)) >= 2:
        return True
    if len(stripped) < 40:
        return False
    if len(MULTI_STEP.findall(stripped)) >= 2:
        return True
    # A long request with at least one signal is worth planning.
    return len(stripped) > 200 and bool(MULTI_STEP.search(stripped))


class Planner:
    def __init__(self, settings: Any, backend: Any):
        self.settings = settings
        self.backend = backend

    def should_plan(self, text: str, *, has_images: bool = False) -> bool:
        mode = self.settings.agent.plan
        if mode == "never" or has_images:
            return False
        if mode == "always":
            return True
        return looks_multi_step(text)

    async def plan(self, text: str, *, model: str | None = None) -> Plan:
        """Ask for a checklist. A failure here is not fatal -- just no plan."""
        try:
            raw = await self.backend.complete(
                [
                    {"role": "system", "content": PLAN_PROMPT},
                    {"role": "user", "content": text[:4000]},
                ],
                model=model or self.settings.models.chat,
                temperature=0.2,
                max_tokens=300,
            )
        except Exception:
            return Plan()
        return Plan(steps=_parse_steps(raw))

    async def verify(
        self, request: str, answer: str, *, tools_used: list[str], model: str | None = None
    ) -> Verdict:
        """Second opinion on whether the answer really addresses the request."""
        if not answer.strip():
            return Verdict(ok=False, missing="the assistant produced no answer")
        context = (
            f"REQUEST:\n{request[:3000]}\n\n"
            f"TOOLS USED: {', '.join(tools_used) if tools_used else 'none'}\n\n"
            f"ANSWER:\n{answer[:6000]}"
        )
        try:
            raw = await self.backend.complete(
                [
                    {"role": "system", "content": VERIFY_PROMPT},
                    {"role": "user", "content": context},
                ],
                model=model or self.settings.models.chat,
                temperature=0.0,
                max_tokens=200,
            )
        except Exception:
            # If the checker is unavailable, do not block the answer.
            return Verdict(ok=True)
        return _parse_verdict(raw)


def _parse_steps(raw: str) -> list[str]:
    from .protocol import parse_response

    text = parse_response(raw).text.strip()
    if not text or "NO_PLAN" in text.upper():
        return []
    steps = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:\d+[.)]|[-*+])\s*", "", line).strip()
        # Drop headers and chatter the model added despite instructions.
        if not line or line.endswith(":") or len(line) < 4:
            continue
        steps.append(line[:200])
    return steps[:6]


def _parse_verdict(raw: str) -> Verdict:
    from .protocol import parse_response

    text = parse_response(raw).text.strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        # Unparseable means we learned nothing; do not fail the answer on it.
        return Verdict(ok=True)
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return Verdict(ok=True)
    if not isinstance(data, dict):
        return Verdict(ok=True)
    ok = data.get("ok")
    if isinstance(ok, str):
        ok = ok.strip().lower() not in {"false", "no", "0"}
    return Verdict(
        ok=bool(ok) if ok is not None else True,
        missing=str(data.get("missing", ""))[:500],
    )
