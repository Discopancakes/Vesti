"""Text protocols for models without a native tool-calling channel.

Three formats show up in practice on local models:

* **Hermes / ChatML** -- ``<tool_call>{"name": ..., "arguments": {...}}</tool_call>``.
  Nous Hermes, many Qwen fine-tunes, and most function-calling GGUFs emit this.
* **Fenced JSON** -- a ```tool_call code block. What smaller models produce when
  you ask them nicely.
* **Reasoning tags** -- ``<think>``/``<thinking>``/``<scratchpad>`` wrappers from
  reasoning models (DeepSeek-R1, QwQ, Qwen3). Not tool calls, but they must be
  peeled off the visible answer instead of being dumped into the chat window.

Everything here is pure string handling so it can be tested without a model.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

HERMES_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
FENCED_CALL = re.compile(r"```(?:tool_call|json)?\s*(\{\s*\"name\".*?\})\s*```", re.DOTALL)
REASONING = re.compile(
    r"<(think|thinking|scratchpad|reasoning)>(.*?)</\1>", re.DOTALL | re.IGNORECASE
)
# An unclosed reasoning tag: everything after it is still being generated.
OPEN_REASONING = re.compile(r"<(think|thinking|scratchpad|reasoning)>", re.IGNORECASE)

# Any prefix of these markers could still become a real one mid-stream.
PARTIAL_MARKERS = ("<tool_call>", "<think>", "<thinking>", "<scratchpad>", "<reasoning>", "```")


@dataclass
class ParsedResponse:
    """A model turn split into its parts."""

    text: str                              # what the user should see
    reasoning: str = ""                    # hidden chain of thought, if any
    calls: list[dict[str, Any]] = None     # [{"name": ..., "arguments": {...}}]

    def __post_init__(self) -> None:
        if self.calls is None:
            self.calls = []


def parse_response(raw: str) -> ParsedResponse:
    """Split a complete model response into visible text, reasoning, and tool calls."""
    reasoning_parts = [match.group(2).strip() for match in REASONING.finditer(raw)]
    text = REASONING.sub("", raw)

    # A reasoning block the model never closed: treat the remainder as reasoning.
    open_match = OPEN_REASONING.search(text)
    if open_match:
        reasoning_parts.append(text[open_match.end():].strip())
        text = text[: open_match.start()]

    calls: list[dict[str, Any]] = []
    for pattern in (HERMES_CALL, FENCED_CALL):
        for match in pattern.finditer(text):
            parsed = _parse_call(match.group(1))
            if parsed:
                calls.append(parsed)
        text = pattern.sub("", text)

    return ParsedResponse(
        text=_tidy(text),
        reasoning="\n\n".join(part for part in reasoning_parts if part),
        calls=calls,
    )


def _parse_call(payload: str) -> dict[str, Any] | None:
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    name = data.get("name") or data.get("tool") or data.get("function")
    if not isinstance(name, str) or not name:
        return None
    arguments = data.get("arguments")
    if arguments is None:
        arguments = data.get("parameters", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {}
    return {"name": name, "arguments": arguments if isinstance(arguments, dict) else {}}


class StreamFilter:
    """Incrementally splits a token stream into visible text and reasoning.

    The hard part is that a marker arrives one token at a time: by the time we
    have seen ``<to`` we cannot yet tell prose from the start of a tool call. So
    any tail that is still a viable prefix of a marker is withheld until it
    either completes into a marker or is ruled out.
    """

    def __init__(self) -> None:
        self.raw = ""
        self._emitted = 0
        self._reasoned = 0
        self.in_reasoning = False

    def feed(self, token: str) -> tuple[str, str]:
        """Add a token. Returns (visible_delta, reasoning_delta)."""
        self.raw += token
        visible, reasoning = self._split(self.raw)

        visible_delta = visible[self._emitted:] if len(visible) > self._emitted else ""
        reasoning_delta = reasoning[self._reasoned:] if len(reasoning) > self._reasoned else ""
        self._emitted = len(visible)
        self._reasoned = len(reasoning)
        return visible_delta, reasoning_delta

    def finish(self) -> ParsedResponse:
        """Flush at end of stream and return the fully parsed turn."""
        return parse_response(self.raw)

    @property
    def emitted(self) -> int:
        """How many characters of visible text have already been handed out."""
        return self._emitted

    def tail(self, parsed: ParsedResponse) -> str:
        """Visible text still held back when the stream ended."""
        return parsed.text[self._emitted :]

    def _split(self, text: str) -> tuple[str, str]:
        parsed = parse_response(text)
        visible, reasoning = parsed.text, parsed.reasoning

        # parse_response only removes *completed* markers. A marker that has
        # opened but not yet closed is still streaming in, so cut there.
        cut = _open_marker_index(visible)
        if cut is not None:
            visible = visible[:cut]

        # And hold back a trailing run that could still grow into a marker.
        held = _held_suffix(visible)
        if held:
            visible = visible[: -len(held)]
        return visible, reasoning


def _open_marker_index(text: str) -> int | None:
    """Index where an opened-but-unclosed marker begins, if there is one."""
    opener = text.rfind("<tool_call>")
    if opener != -1 and "</tool_call>" not in text[opener:]:
        return opener

    # An unclosed ``` fence is only withheld when it announces a tool call;
    # a plain code block should stream so the user watches it being written.
    fence = text.rfind("```")
    if fence != -1 and text.count("```") % 2 == 1:
        opener_word = text[fence + 3 :].split("\n", 1)[0].strip().lower()
        if opener_word in {"tool_call", "json"} or "tool_call".startswith(opener_word):
            return fence
    return None


def _held_suffix(text: str) -> str:
    """The trailing run that could still grow into a marker, if any."""
    for size in range(min(len(text), 12), 0, -1):
        tail = text[-size:]
        if any(marker.startswith(tail) for marker in PARTIAL_MARKERS):
            return tail
    return ""


def _tidy(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def hermes_system_block(tools: list[dict[str, Any]]) -> str:
    """The tool-listing block Hermes-style models are fine-tuned to expect."""
    listing = "\n".join(json.dumps(tool) for tool in tools)
    return (
        "You are a function-calling AI. You are given tools inside <tools></tools>. "
        "Call one or more of them to answer the user's question. Do not assume what "
        "values to plug in -- if you need a value you do not have, ask or look it up.\n"
        f"<tools>\n{listing}\n</tools>\n\n"
        "For each call, return a JSON object with the function name and arguments "
        "inside <tool_call></tool_call> tags:\n"
        '<tool_call>\n{"name": "<function-name>", "arguments": <args-dict>}\n</tool_call>\n'
        "After the results come back, use them to answer. If no tool is needed, "
        "just answer directly."
    )
