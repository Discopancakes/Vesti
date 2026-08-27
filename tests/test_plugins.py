"""Plugin loading: the extension mechanism must be hard to break."""

import pytest

from vesti.plugins import load_plugins, reset_cache, scaffold
from vesti.tools import registry


@pytest.fixture
def plugin_dir(settings, tmp_path):
    directory = tmp_path / "plugins"
    directory.mkdir()
    settings.plugins_dir = str(directory)
    reset_cache()
    yield directory
    reset_cache()
    # Keep the global registry clean between tests.
    for name in ("hello_plugin", "broken_tool", "second_tool", "my_thing"):
        registry._tools.pop(name, None)


GOOD = '''
from vesti.tools import ToolContext, ToolResult, obj, registry, required

@registry.register(
    "hello_plugin",
    "Say hello from a plugin.",
    required(obj(who={"type": "string"}), "who"),
)
def hello_plugin(who: str) -> ToolResult:
    return ToolResult(content=f"hello {who}")
'''


def test_a_plugin_adds_its_tool(plugin_dir, settings):
    (plugin_dir / "hello.py").write_text(GOOD)
    report = load_plugins(settings)

    assert report.ok
    assert "hello.py" in report.loaded
    assert "hello_plugin" in report.new_tools
    assert registry.get("hello_plugin") is not None


async def test_a_plugin_tool_actually_runs(plugin_dir, settings):
    (plugin_dir / "hello.py").write_text(GOOD)
    load_plugins(settings)

    from vesti.tools import ToolContext

    result = await registry.get("hello_plugin").run(
        ToolContext(settings=settings), who="world"
    )
    assert result.ok and result.content == "hello world"


def test_a_broken_plugin_is_reported_but_does_not_stop_the_others(plugin_dir, settings):
    (plugin_dir / "broken.py").write_text("this is not valid python ===")
    (plugin_dir / "hello.py").write_text(GOOD)

    report = load_plugins(settings)
    assert not report.ok
    assert "broken.py" in report.failed
    assert "hello.py" in report.loaded
    assert registry.get("hello_plugin") is not None


def test_a_plugin_that_raises_at_import_is_caught(plugin_dir, settings):
    (plugin_dir / "explodes.py").write_text("raise RuntimeError('boom')")
    report = load_plugins(settings)
    assert "explodes.py" in report.failed
    assert "boom" in report.failed["explodes.py"]


def test_underscore_files_are_skipped(plugin_dir, settings):
    (plugin_dir / "_helper.py").write_text("raise RuntimeError('should not run')")
    report = load_plugins(settings)
    assert report.ok and report.loaded == []


def test_missing_plugin_directory_is_fine(settings, tmp_path):
    reset_cache()
    settings.plugins_dir = str(tmp_path / "does-not-exist")
    report = load_plugins(settings)
    assert report.ok and report.loaded == []


def test_scaffold_writes_a_plugin_that_loads(plugin_dir, settings):
    path = scaffold(settings, "My Thing")
    assert path.exists() and path.name == "my_thing.py"

    report = load_plugins(settings)
    assert report.ok, report.failed
    assert "my_thing" in report.new_tools


async def test_the_scaffolded_tool_runs_out_of_the_box(plugin_dir, settings):
    scaffold(settings, "my_thing")
    load_plugins(settings)

    from vesti.tools import ToolContext

    result = await registry.get("my_thing").run(
        ToolContext(settings=settings), subject="a test"
    )
    assert result.ok and "a test" in result.content


def test_scaffold_refuses_to_clobber(plugin_dir, settings):
    scaffold(settings, "my_thing")
    with pytest.raises(FileExistsError):
        scaffold(settings, "my_thing")


def test_scaffold_rejects_a_nameless_plugin(plugin_dir, settings):
    with pytest.raises(ValueError):
        scaffold(settings, "!!!")


def test_loading_twice_does_not_double_report(plugin_dir, settings):
    """The CLI and the server both load plugins; the second call is a no-op."""
    (plugin_dir / "hello.py").write_text(GOOD)
    first = load_plugins(settings)
    second = load_plugins(settings)
    assert first.loaded == ["hello.py"]
    assert second.loaded == ["hello.py"]
    assert second.cached is True     # so the caller knows not to re-report


def test_a_cached_load_is_flagged_so_callers_report_once(plugin_dir, settings):
    (plugin_dir / "broken.py").write_text("raise RuntimeError('boom')")
    first = load_plugins(settings)
    second = load_plugins(settings)
    assert first.cached is False
    assert second.cached is True
    assert second.failed == first.failed


def test_force_reloads(plugin_dir, settings):
    (plugin_dir / "hello.py").write_text(GOOD)
    load_plugins(settings)
    again = load_plugins(settings, force=True)
    assert again.cached is False and "hello.py" in again.loaded
