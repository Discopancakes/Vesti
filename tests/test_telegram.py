"""Telegram bridge tests, against a mocked Bot API."""

import json

import httpx
import pytest

from vesti.telegram import TelegramBridge, _chunks, to_telegram_html

FENCE = "```"


# ---- markdown -> telegram html -----------------------------------------


def test_plain_text_is_escaped():
    assert to_telegram_html("5 < 6 & 7 > 2") == "5 &lt; 6 &amp; 7 &gt; 2"


def test_bold_italic_strike():
    assert to_telegram_html("**bold**") == "<b>bold</b>"
    assert to_telegram_html("*it*") == "<i>it</i>"
    assert to_telegram_html("~~gone~~") == "<s>gone</s>"


def test_headings_become_bold():
    assert to_telegram_html("## Title") == "<b>Title</b>"


def test_inline_code_is_escaped_inside_the_tag():
    assert to_telegram_html("run `a < b`") == "run <code>a &lt; b</code>"


def test_code_block_keeps_language_and_escapes():
    out = to_telegram_html(FENCE + "python\nif a < b:\n    pass\n" + FENCE)
    assert out.startswith('<pre><code class="language-python">')
    assert "a &lt; b" in out
    assert "```" not in out


def test_markdown_inside_a_code_block_is_left_alone():
    out = to_telegram_html(FENCE + "\n**not bold**\n" + FENCE)
    assert "<b>" not in out and "**not bold**" in out


def test_links():
    assert to_telegram_html("[docs](https://x.io)") == '<a href="https://x.io">docs</a>'


def test_bullets_become_dots():
    assert to_telegram_html("- one\n- two") == "• one\n• two"


def test_no_unsupported_tags_survive():
    """An unknown tag makes Telegram reject the whole message."""
    out = to_telegram_html("# H\n\n- a\n\n| t | b |\n\n<div>raw</div>")
    for tag in ("<div", "<h1", "<ul", "<table", "<p>"):
        assert tag not in out


# ---- chunking -----------------------------------------------------------


def test_chunks_splits_on_line_boundaries():
    text = "\n".join(f"line {i}" for i in range(100))
    parts = _chunks(text, size=100)
    assert all(len(p) <= 100 for p in parts)
    assert "".join(parts) == text


def test_chunks_handles_one_enormous_line():
    parts = _chunks("x" * 250, size=100)
    assert [len(p) for p in parts] == [100, 100, 50]


def test_chunks_of_empty_text():
    assert _chunks("") == []


# ---- bridge behaviour ---------------------------------------------------


@pytest.fixture
def bridge(settings, monkeypatch):
    settings.telegram.token = "test-token"
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content) if request.content else {}
        sent.append((method, body))
        if method == "getMe":
            return httpx.Response(200, json={"ok": True,
                                             "result": {"id": 99, "username": "vestibot"}})
        if method == "sendMessage":
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})
        return httpx.Response(200, json={"ok": True, "result": {}})

    bridge = TelegramBridge(settings)
    bridge.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    bridge.me = {"id": 99, "username": "vestibot"}
    bridge.sent = sent
    yield bridge
    bridge.store.close()


def message(text="hi", chat_type="private", user_id=1, **extra):
    return {
        "chat": {"id": 555, "type": chat_type},
        "from": {"id": user_id, "username": "sam"},
        "text": text,
        **extra,
    }


def test_first_user_claims_the_bot(bridge):
    assert bridge.settings.telegram.allowed_users == []
    assert bridge.is_allowed({"id": 1, "username": "sam"}) is True
    assert bridge.settings.telegram.allowed_users == ["@sam"]


def test_other_users_are_refused_once_claimed(bridge):
    bridge.settings.telegram.allowed_users = ["@sam"]
    assert bridge.is_allowed({"id": 1, "username": "sam"}) is True
    assert bridge.is_allowed({"id": 2, "username": "someone"}) is False


def test_numeric_ids_are_accepted(bridge):
    bridge.settings.telegram.allowed_users = ["4242"]
    assert bridge.is_allowed({"id": 4242}) is True
    assert bridge.is_allowed({"id": 1}) is False


def test_private_chats_always_get_an_answer(bridge):
    assert bridge.should_answer(message(), "hi") is True


def test_group_needs_a_mention(bridge):
    assert bridge.should_answer(message(chat_type="group"), "hello everyone") is False
    assert bridge.should_answer(message(chat_type="group"), "@vestibot hello") is True


def test_group_reply_to_the_bot_counts_as_a_mention(bridge):
    msg = message(chat_type="group", reply_to_message={"from": {"id": 99}})
    assert bridge.should_answer(msg, "and what about this") is True


def test_group_reply_to_someone_else_does_not(bridge):
    msg = message(chat_type="group", reply_to_message={"from": {"id": 7}})
    assert bridge.should_answer(msg, "yeah agreed") is False


def test_mention_requirement_can_be_disabled(bridge):
    bridge.settings.telegram.group_requires_mention = False
    assert bridge.should_answer(message(chat_type="group"), "anything") is True


async def test_help_command_is_handled(bridge):
    assert await bridge.command(555, "/help") is True
    methods = [m for m, _ in bridge.sent]
    assert "sendMessage" in methods


async def test_unknown_command_falls_through_to_the_model(bridge):
    assert await bridge.command(555, "/nonsense") is False


async def test_persona_command_sets_and_validates(bridge):
    await bridge.command(555, "/persona coder")
    assert bridge.personas[555] == "coder"

    await bridge.command(555, "/persona nonsense")
    assert bridge.personas[555] == "coder"      # unchanged


async def test_new_command_resets_the_conversation(bridge):
    bridge.conversations[555] = "old"
    await bridge.command(555, "/new")
    assert 555 not in bridge.conversations


async def test_command_works_with_an_at_suffix_in_groups(bridge):
    """In groups Telegram sends /help@vestibot."""
    assert await bridge.command(555, "/help@vestibot") is True


def test_render_notes_which_tools_ran(bridge):
    out = bridge.render("The answer.", ["web_search", "web_search", "fetch_url"])
    assert "web_search" in out and "fetch_url" in out
    assert out.count("web_search") == 1     # de-duplicated
    assert "The answer." in out
