
from vesti.protocol import StreamFilter, parse_response

FENCE = "```"


def test_plain_text_passes_through():
    parsed = parse_response("Just an answer.")
    assert parsed.text == "Just an answer."
    assert parsed.calls == [] and parsed.reasoning == ""


def test_hermes_tool_call():
    raw = 'Sure.\n<tool_call>\n{"name": "web_search", "arguments": {"query": "cats"}}\n</tool_call>'
    parsed = parse_response(raw)
    assert parsed.calls == [{"name": "web_search", "arguments": {"query": "cats"}}]
    assert "tool_call" not in parsed.text
    assert parsed.text == "Sure."


def test_multiple_hermes_calls_in_one_turn():
    raw = (
        '<tool_call>{"name": "a", "arguments": {}}</tool_call>'
        '<tool_call>{"name": "b", "arguments": {"x": 1}}</tool_call>'
    )
    parsed = parse_response(raw)
    assert [c["name"] for c in parsed.calls] == ["a", "b"]
    assert parsed.calls[1]["arguments"] == {"x": 1}


def test_fenced_tool_call():
    raw = FENCE + 'tool_call\n{"name": "current_time", "arguments": {}}\n' + FENCE
    parsed = parse_response(raw)
    assert parsed.calls[0]["name"] == "current_time"


def test_arguments_given_as_a_json_string():
    raw = '<tool_call>{"name": "a", "arguments": "{\\"q\\": 1}"}</tool_call>'
    assert parse_response(raw).calls[0]["arguments"] == {"q": 1}


def test_malformed_json_is_ignored_not_raised():
    parsed = parse_response("<tool_call>{broken json}</tool_call>")
    assert parsed.calls == []


def test_call_without_a_name_is_ignored():
    assert parse_response('<tool_call>{"arguments": {}}</tool_call>').calls == []


def test_reasoning_is_separated_from_the_answer():
    raw = "<think>The user wants X. I should say Y.</think>The answer is Y."
    parsed = parse_response(raw)
    assert parsed.text == "The answer is Y."
    assert "The user wants X" in parsed.reasoning


def test_unclosed_reasoning_block_does_not_leak():
    parsed = parse_response("<think>still thinking about it")
    assert parsed.text == ""
    assert "still thinking" in parsed.reasoning


def test_reasoning_and_tool_call_together():
    raw = (
        "<think>I need to search.</think>"
        '<tool_call>{"name": "web_search", "arguments": {"query": "x"}}</tool_call>'
    )
    parsed = parse_response(raw)
    assert parsed.calls[0]["name"] == "web_search"
    assert "I need to search" in parsed.reasoning
    assert parsed.text == ""


def test_code_fence_is_not_mistaken_for_a_tool_call():
    raw = "Here:\n" + FENCE + 'python\nprint({"name": "not a call"})\n' + FENCE
    parsed = parse_response(raw)
    assert parsed.calls == []
    assert "print" in parsed.text


# ---- streaming ---------------------------------------------------------


def stream(tokens):
    """Feed tokens one at a time and collect what the user would have seen."""
    filt = StreamFilter()
    visible, reasoning = "", ""
    for token in tokens:
        v, r = filt.feed(token)
        visible += v
        reasoning += r
    return visible, reasoning, filt.finish()


def test_stream_emits_plain_text_progressively():
    visible, _, _ = stream(["Hel", "lo ", "wor", "ld"])
    assert visible == "Hello world"


def test_stream_never_leaks_a_tool_call_tag():
    tokens = ["Check", "ing", " ", "<tool", "_call>", '{"name"', ': "a", ',
              '"arguments": {}}', "</tool", "_call>"]
    visible, _, parsed = stream(tokens)
    assert "<tool_call" not in visible and "name" not in visible
    assert visible.strip() == "Checking"
    assert parsed.calls[0]["name"] == "a"


def test_stream_never_leaks_a_think_tag():
    tokens = ["<think", ">", "hmm", " maybe", "</think", ">", "Answer", " is 4"]
    visible, reasoning, _ = stream(tokens)
    assert "<think" not in visible
    assert visible.strip() == "Answer is 4"
    assert "hmm maybe" in reasoning


def test_stream_releases_text_that_only_looked_like_a_marker():
    """A '<' that turns out to be prose must not be swallowed forever."""
    visible, _, _ = stream(["compare ", "a <", "b and ", "c"])
    assert visible == "compare a <b and c"


def test_stream_handles_a_backtick_that_becomes_a_code_fence():
    visible, _, _ = stream(["run ", "`", "ls", "`", " now"])
    assert visible == "run `ls` now"


def test_stream_is_monotonic():
    """Whatever was emitted must never need to be retracted."""
    filt = StreamFilter()
    seen = ""
    for token in ["The ", "<think>", "x", "</think>", "answer ", "is ", "42"]:
        visible, _ = filt.feed(token)
        seen += visible
    assert seen.startswith("The ")
    assert "42" in seen and "<think>" not in seen
