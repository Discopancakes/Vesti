"""Context budgeting: the prompt must never silently lose its own question."""


from vesti.budget import estimate_tokens, fit, message_tokens, shorten


def msg(role, content, **extra):
    return {"role": role, "content": content, **extra}


# ---- estimation ---------------------------------------------------------


def test_estimate_scales_with_length():
    assert estimate_tokens("") == 0
    assert estimate_tokens("hello") < estimate_tokens("hello " * 100)


def test_message_tokens_counts_tool_calls():
    plain = msg("assistant", "hi")
    with_call = {
        **plain,
        "tool_calls": [{"function": {"name": "web_search", "arguments": '{"q": "x"}'}}],
    }
    assert message_tokens(with_call) > message_tokens(plain)


def test_images_are_counted_as_expensive():
    assert message_tokens(msg("user", "what is this", images=["b64"])) > 500


# ---- shortening ---------------------------------------------------------


def test_shorten_leaves_short_text_alone():
    assert shorten("brief", 100) == "brief"


def test_shorten_keeps_head_and_tail():
    text = "START" + ("x" * 5000) + "END"
    out = shorten(text, 500)
    assert len(out) <= 500
    assert out.startswith("START") and out.endswith("END")
    assert "trimmed" in out


def test_shorten_to_nothing():
    assert shorten("anything", 0) == ""


# ---- fitting ------------------------------------------------------------


def test_a_prompt_that_already_fits_is_untouched():
    messages = [msg("system", "be helpful"), msg("user", "hi")]
    out, report = fit(messages, num_ctx=8192, reserve_output=1024)
    assert out == messages and report.changed is False


def test_a_huge_tool_result_is_shortened_not_dropped():
    messages = [
        msg("system", "be helpful"),
        msg("user", "run the script"),
        msg("assistant", ""),
        msg("tool", "OUTPUT_START" + "x" * 200_000 + "OUTPUT_END", name="run_python"),
        msg("user", "so what happened?"),
    ]
    out, report = fit(messages, num_ctx=4096, reserve_output=512)

    assert report.trimmed_tools >= 1
    assert len(out) == len(messages), "nothing should have been dropped yet"
    tool = next(m for m in out if m["role"] == "tool")
    assert "OUTPUT_START" in tool["content"] and "OUTPUT_END" in tool["content"]


def test_the_system_prompt_and_last_question_always_survive():
    """The two things whose loss would silently corrupt the answer."""
    messages = [msg("system", "SYSTEM_PROMPT " + "s" * 2000)]
    for i in range(60):
        messages.append(msg("user", f"old question {i} " + "q" * 2000))
        messages.append(msg("assistant", f"old answer {i} " + "a" * 2000))
    messages.append(msg("user", "THE_ACTUAL_QUESTION"))

    out, report = fit(messages, num_ctx=2048, reserve_output=512)

    assert out[0]["content"].startswith("SYSTEM_PROMPT")
    assert out[-1]["content"] == "THE_ACTUAL_QUESTION"
    assert report.dropped_messages > 0


def test_oldest_turns_go_before_recent_ones():
    messages = [msg("system", "s")]
    for i in range(30):
        messages.append(msg("user", f"turn {i} " + "x" * 1500))
    messages.append(msg("user", "latest"))

    out, _ = fit(messages, num_ctx=2048, reserve_output=256)
    survivors = [m["content"] for m in out]
    assert "latest" in survivors
    assert not any(s.startswith("turn 0 ") for s in survivors)


def test_prompted_protocol_tool_results_are_recognised():
    """Models without a tool role get results as user turns."""
    big = "tool_result for run_python:\n" + "y" * 100_000
    messages = [
        msg("system", "s"),
        msg("user", "do it"),
        msg("user", big),
        msg("user", "and now?"),
    ]
    out, report = fit(messages, num_ctx=2048, reserve_output=256)
    assert report.trimmed_tools >= 1
    assert len(out) == len(messages)


def test_hermes_tool_responses_are_recognised():
    big = "<tool_response>\n" + "z" * 100_000 + "\n</tool_response>"
    messages = [msg("system", "s"), msg("user", "go"), msg("user", big), msg("user", "?")]
    _, report = fit(messages, num_ctx=2048, reserve_output=256)
    assert report.trimmed_tools >= 1


def test_a_single_enormous_question_is_sent_rather_than_mangled():
    """If only protected messages remain, send them and let the server decide."""
    messages = [msg("system", "s" * 50_000), msg("user", "q" * 50_000)]
    out, report = fit(messages, num_ctx=1024, reserve_output=256)
    assert len(out) == 2
    assert report.dropped_messages == 0


def test_report_shows_the_saving():
    messages = [msg("system", "s"), msg("user", "go")]
    messages += [msg("tool", "x" * 50_000, name="t") for _ in range(5)]
    messages.append(msg("user", "done?"))
    _, report = fit(messages, num_ctx=4096, reserve_output=512)
    assert report.after < report.before
