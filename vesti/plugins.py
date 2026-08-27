"""Plugin loading.

Drop a Python file into the plugins directory and its tools become available on
the next restart. That is the whole extension mechanism -- no registry, no
manifest, no packaging step.

A plugin is just a module that registers tools::

    from vesti.tools import ToolContext, ToolResult, registry, obj, required

    @registry.register(
        "spotify_play",
        "Play something on the living-room speaker.",
        required(obj(query={"type": "string"}), "query"),
    )
    async def spotify_play(ctx: ToolContext, query: str) -> ToolResult:
        ...
        return ToolResult(content=f"Playing {query}.")

Then add "spotify_play" to `tools.enabled` in vesti.toml.

A plugin that raises on import is reported and skipped: one broken file must not
stop the assistant from starting.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger("vesti.plugins")

TEMPLATE = '''"""{name} — a Vesti plugin.

Add "{slug}" to tools.enabled in vesti.toml to switch it on.
"""

from vesti.tools import ToolContext, ToolResult, obj, registry, required


@registry.register(
    "{slug}",
    "Describe what this tool does. The model reads this to decide when to call it, "
    "so be specific about when it is the right choice.",
    required(
        obj(
            subject={{"type": "string", "description": "What to act on"}},
        ),
        "subject",
    ),
)
async def {slug}(ctx: ToolContext, subject: str) -> ToolResult:
    # ctx.settings   -- the loaded config
    # ctx.workspace  -- the sandboxed working directory
    # ctx.memory     -- long-term memory (await ctx.memory.remember(...))
    # ctx.backend    -- the local model, for a nested call
    return ToolResult(
        content=f"{slug} ran against {{subject!r}}.",
        data={{"subject": subject}},
    )
'''


@dataclass
class LoadReport:
    loaded: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    new_tools: list[str] = field(default_factory=list)
    # True when this call hit the cache, so callers can report once rather than
    # once per entry point that happens to load plugins.
    cached: bool = False

    @property
    def ok(self) -> bool:
        return not self.failed


def plugins_dir(settings) -> Path:
    return Path(settings.plugins_dir).expanduser()


# Loading is process-wide and registers into a global registry, so repeat
# calls (CLI startup, then the server's lifespan) must be a no-op rather than
# re-importing and re-reporting the same files.
_CACHE: dict[str, LoadReport] = {}


def load_plugins(settings, *, force: bool = False) -> LoadReport:
    """Import every .py file in the plugins directory. Idempotent."""
    from .tools import registry

    report = LoadReport()
    directory = plugins_dir(settings)
    key = str(directory)
    if not force and key in _CACHE:
        hit = _CACHE[key]
        return LoadReport(
            loaded=hit.loaded, failed=hit.failed, new_tools=hit.new_tools, cached=True
        )
    if not directory.exists():
        _CACHE[key] = report
        return report

    before = {tool.name for tool in registry.all()}
    # Let plugins import helper modules that sit alongside them.
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

    for path in sorted(directory.glob("*.py")):
        if path.name.startswith("_"):
            continue
        module_name = f"vesti_plugin_{path.stem}"
        try:
            spec = importlib.util.spec_from_file_location(module_name, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"could not load {path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
        except Exception as exc:
            # One broken plugin must not stop the assistant from starting.
            sys.modules.pop(module_name, None)
            report.failed[path.name] = f"{type(exc).__name__}: {exc}"
            log.debug("plugin %s failed to load:\n%s", path.name, traceback.format_exc())
            continue
        report.loaded.append(path.name)

    report.new_tools = sorted({tool.name for tool in registry.all()} - before)
    _CACHE[key] = report
    return report


def reset_cache() -> None:
    """Forget what has been loaded. For tests and for a future live reload."""
    _CACHE.clear()


def scaffold(settings, name: str) -> Path:
    """Write a working starter plugin and return its path."""
    slug = "".join(char if char.isalnum() else "_" for char in name.lower()).strip("_")
    if not slug:
        raise ValueError("give the plugin a name with at least one letter or digit")
    directory = plugins_dir(settings)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{slug}.py"
    if path.exists():
        raise FileExistsError(f"{path} already exists")
    path.write_text(TEMPLATE.format(name=name, slug=slug), encoding="utf-8")
    return path
