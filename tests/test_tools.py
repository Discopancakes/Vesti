import pytest

from vesti.tools import ToolContext, registry
from vesti.tools.web import extract_text


@pytest.fixture
def ctx(settings):
    return ToolContext(settings=settings, conversation_id="test")


async def test_write_then_read_roundtrip(ctx):
    write = registry.get("write_file")
    result = await write.run(ctx, path="notes/hello.txt", content="hi there")
    assert result.ok

    read = registry.get("read_file")
    result = await read.run(ctx, path="notes/hello.txt")
    assert "hi there" in result.content


async def test_append_mode(ctx):
    write = registry.get("write_file")
    await write.run(ctx, path="log.txt", content="one\n")
    await write.run(ctx, path="log.txt", content="two\n", append=True)
    result = await registry.get("read_file").run(ctx, path="log.txt")
    assert "one" in result.content and "two" in result.content


async def test_path_traversal_is_refused(ctx):
    result = await registry.get("read_file").run(ctx, path="../../../etc/passwd")
    assert not result.ok
    assert "outside the workspace" in result.content


async def test_absolute_path_outside_workspace_is_refused(ctx):
    result = await registry.get("write_file").run(ctx, path="/etc/evil", content="x")
    assert not result.ok


async def test_read_missing_file(ctx):
    result = await registry.get("read_file").run(ctx, path="nope.txt")
    assert not result.ok and "does not exist" in result.content


async def test_run_python_captures_stdout(ctx):
    result = await registry.get("run_python").run(ctx, code="print(6 * 7)")
    assert result.ok
    assert "42" in result.content


async def test_run_python_reports_failure(ctx):
    result = await registry.get("run_python").run(ctx, code="raise ValueError('boom')")
    assert not result.ok
    assert "boom" in result.content


async def test_run_python_times_out(ctx):
    result = await registry.get("run_python").run(
        ctx, code="import time; time.sleep(10)", timeout=1
    )
    assert not result.ok
    assert "killed after 1s" in result.content


async def test_shell_respects_allow_flag(ctx):
    result = await registry.get("shell").run(ctx, command="echo hello")
    assert result.ok and "hello" in result.content

    ctx.settings.tools.allow_shell = False
    result = await registry.get("shell").run(ctx, command="echo hello")
    assert not result.ok and "disabled" in result.content


async def test_list_dir(ctx):
    await registry.get("write_file").run(ctx, path="a.txt", content="a")
    result = await registry.get("list_dir").run(ctx, path=".")
    assert "a.txt" in result.content


async def test_current_time_returns_iso(ctx):
    result = await registry.get("current_time").run(ctx)
    assert result.ok and "iso" in result.data


async def test_bad_arguments_do_not_raise(ctx):
    result = await registry.get("write_file").run(ctx, wrong="argument")
    assert not result.ok
    assert "bad arguments" in result.content


async def test_unknown_kwargs_are_reported(ctx):
    result = await registry.get("list_dir").run(ctx, path=".", nonsense=1)
    assert not result.ok


def test_registry_honours_enabled_list(settings):
    settings.tools.enabled = ["current_time"]
    names = [tool.name for tool in registry.enabled(settings)]
    assert names == ["current_time"]


def test_shell_hidden_when_not_allowed(settings):
    settings.tools.allow_shell = False
    assert "shell" not in [tool.name for tool in registry.enabled(settings)]


def test_html_to_text():
    html = "<html><head><style>p{color:red}</style></head><body><h1>Title</h1>" \
           "<p>Hello &amp; welcome</p><script>alert(1)</script></body></html>"
    text = extract_text(html)
    assert "Title" in text and "Hello & welcome" in text
    assert "alert" not in text and "color:red" not in text
