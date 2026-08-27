"""Keeping a prompt inside the model's context window.

A single turn can accumulate a lot: sixty messages of history, a 20,000
character Python result, a fetched web page, a file read. Past `num_ctx` the
server silently drops the *start* of the prompt -- which is the system prompt
and the user's actual question. The answer that comes back looks confident and
has forgotten what it was asked.

So the prompt is measured and trimmed before it is sent, with an order of
sacrifice that keeps the important parts:

1. The system prompt and the most recent user turn are never trimmed.
2. Oldest tool results go first, and large ones are shortened from the middle
   (the head and tail of a traceback or a file matter; the middle rarely does).
3. Then the oldest conversation turns are dropped.

Token counting is an estimate. Tokenizers differ per model and asking the
server to count would cost a round trip per turn, so this uses a conservative
characters-per-token ratio and leaves headroom.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# Deliberately pessimistic. English prose is nearer 4 chars/token, but code,
# JSON and non-Latin scripts are denser, and under-estimating is what causes
# the failure this module exists to prevent.
CHARS_PER_TOKEN = 3.2

# What a trimmed tool result is cut down to, before the middle is elided.
MIN_TOOL_CHARS = 400

ELISION = "\n\n...[{n} characters trimmed to fit the context window]...\n\n"


def estimate_tokens(text: str) -> int:
    """Rough token count for a string."""
    if not text:
        return 0
    return int(len(text) / CHARS_PER_TOKEN) + 1


def message_tokens(message: dict[str, Any]) -> int:
    """Rough token count for one message, including its tool calls."""
    total = estimate_tokens(str(message.get("content") or ""))
    for call in message.get("tool_calls") or []:
        function = call.get("function") or call
        total += estimate_tokens(str(function.get("name", "")))
        total += estimate_tokens(str(function.get("arguments", "")))
    # Per-message chat-template overhead (role markers, delimiters).
    total += 4
    # An image is expensive and not measurable from here; assume a typical
    # vision encoder's per-tile cost rather than pretending it is free.
    total += 800 * len(message.get("images") or [])
    return total


def shorten(text: str, limit: int) -> str:
    """Cut a string to `limit` characters, elided from the middle.

    Head and tail are what carry meaning in tool output: the command and its
    first error, then the final result. The middle is usually repetition.
    """
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    marker = ELISION.format(n=len(text) - limit)
    if limit <= len(marker):
        return text[:limit]
    keep = limit - len(marker)
    head = (keep * 2) // 3
    tail = keep - head
    return text[:head] + marker + (text[-tail:] if tail else "")


@dataclass
class TrimReport:
    trimmed_tools: int = 0
    dropped_messages: int = 0
    before: int = 0
    after: int = 0

    @property
    def changed(self) -> bool:
        return bool(self.trimmed_tools or self.dropped_messages)


def fit(
    messages: list[dict[str, Any]],
    *,
    num_ctx: int,
    reserve_output: int,
    headroom: float = 0.9,
) -> tuple[list[dict[str, Any]], TrimReport]:
    """Trim `messages` to fit, returning the new list and what was sacrificed.

    `reserve_output` is space kept for the reply itself; `headroom` leaves a
    margin for the estimate being wrong in the unhelpful direction.
    """
    budget = int((num_ctx - reserve_output) * headroom)
    report = TrimReport(before=sum(message_tokens(m) for m in messages))
    if budget <= 0 or report.before <= budget:
        report.after = report.before
        return messages, report

    working = [dict(message) for message in messages]

    # Never sacrifice the system prompt or the last user turn: they are the
    # instructions and the question.
    protected: set[int] = set()
    for index, message in enumerate(working):
        if message.get("role") == "system":
            protected.add(index)
    for index in range(len(working) - 1, -1, -1):
        if working[index].get("role") == "user":
            protected.add(index)
            break

    def total() -> int:
        return sum(message_tokens(m) for m in working)

    # 1. Shrink tool results, oldest first. Cut with a margin: trimming to
    # exactly the budget leaves it marginally over once the elision marker is
    # added, and would then cost a whole message that did not need to go.
    for index, message in enumerate(working):
        if total() <= budget:
            break
        if index in protected:
            continue
        if message.get("role") != "tool" and not _looks_like_tool_result(message):
            continue
        content = str(message.get("content") or "")
        if len(content) <= MIN_TOOL_CHARS:
            continue
        over = total() - budget
        cut = int(over * CHARS_PER_TOKEN * 1.15) + 64
        target = max(MIN_TOOL_CHARS, len(content) - cut)
        if target < len(content):
            message["content"] = shorten(content, target)
            report.trimmed_tools += 1

    # 2. Still too big: drop the oldest unprotected turns.
    while total() > budget:
        victim = next(
            (i for i in range(len(working)) if i not in protected),
            None,
        )
        if victim is None:
            break  # only protected messages left; send it and let the server cope
        working.pop(victim)
        report.dropped_messages += 1
        protected = {i - 1 if i > victim else i for i in protected}

    report.after = total()
    return working, report


_TOOL_RESULT_PREFIX = re.compile(
    r"^(tool_result for |<tool_response>)", re.IGNORECASE
)


def _looks_like_tool_result(message: dict[str, Any]) -> bool:
    """Models without a tool role get results as user turns; spot those too."""
    if message.get("role") != "user":
        return False
    return bool(_TOOL_RESULT_PREFIX.match(str(message.get("content") or "")))
