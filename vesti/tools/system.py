"""Code execution, filesystem, and shell tools.

These are the tools that make the bot actually useful and also the ones worth
being careful with. Everything is confined to `tools.workspace`, subprocesses
get a wall-clock timeout, and `shell` stays off until you set
`tools.allow_shell = true`.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import os
import sys
import tempfile
from pathlib import Path

from ..sandbox import SandboxUnavailable, resolve, wrap
from .base import ToolContext, ToolResult, obj, registry, required

MAX_OUTPUT = 20_000


@registry.register(
    "run_python",
    "Execute Python code and return its stdout/stderr. Use this for arithmetic, "
    "data wrangling, parsing, plotting to a file -- anything you'd rather compute "
    "than guess. The process starts in the workspace directory.",
    required(
        obj(
            code={"type": "string", "description": "Python source to execute"},
            timeout={"type": "integer", "description": "Seconds before it is killed"},
        ),
        "code",
    ),
    dangerous=True,
)
async def run_python(ctx: ToolContext, code: str, timeout: int | None = None) -> ToolResult:
    limit = int(timeout or ctx.settings.tools.python_timeout)
    workspace = ctx.workspace
    with tempfile.NamedTemporaryFile(
        "w", suffix=".py", dir=workspace, delete=False, encoding="utf-8"
    ) as handle:
        handle.write(code)
        script = Path(handle.name)
    try:
        argv, sandbox = _sandboxed(
            ctx, [sys.executable, "-I", str(script)], workspace
        )
    except SandboxUnavailable as exc:
        script.unlink(missing_ok=True)
        return ToolResult.error(str(exc))
    try:
        result = await _run(argv, cwd=workspace, timeout=limit)
    finally:
        script.unlink(missing_ok=True)
    return _process_result(result, label="python", limit=limit, sandbox=sandbox)


@registry.register(
    "shell",
    "Run a shell command in the workspace and return its output. Disabled unless "
    "tools.allow_shell is true in the config.",
    required(
        obj(
            command={"type": "string", "description": "Command line to run"},
            timeout={"type": "integer", "description": "Seconds before it is killed"},
        ),
        "command",
    ),
    dangerous=True,
)
async def shell(ctx: ToolContext, command: str, timeout: int | None = None) -> ToolResult:
    if not ctx.settings.tools.allow_shell:
        return ToolResult.error(
            "the shell tool is disabled; set tools.allow_shell = true in vesti.toml to enable it"
        )
    limit = int(timeout or ctx.settings.tools.shell_timeout)
    try:
        argv, sandbox = _sandboxed(ctx, ["/bin/sh", "-c", command], ctx.workspace)
    except SandboxUnavailable as exc:
        return ToolResult.error(str(exc))
    result = await _run(argv, cwd=ctx.workspace, timeout=limit)
    return _process_result(result, label="shell", limit=limit, sandbox=sandbox)


@registry.register(
    "read_file",
    "Read a text file from the workspace.",
    required(
        obj(
            path={"type": "string", "description": "Path relative to the workspace"},
            max_chars={"type": "integer", "description": "Truncate to this many characters"},
        ),
        "path",
    ),
)
def read_file(ctx: ToolContext, path: str, max_chars: int = 20000) -> ToolResult:
    try:
        target = ctx.resolve_path(path)
    except PermissionError as exc:
        return ToolResult.error(str(exc))
    if not target.exists():
        return ToolResult.error(f"{path} does not exist")
    if target.is_dir():
        return ToolResult.error(f"{path} is a directory; use list_dir")
    try:
        text = target.read_text("utf-8", errors="replace")
    except OSError as exc:
        return ToolResult.error(f"could not read {path}: {exc}")
    clipped = text[: max(200, int(max_chars))]
    suffix = "\n\n[truncated]" if len(text) > len(clipped) else ""
    return ToolResult(
        content=f"{path}:\n\n{clipped}{suffix}",
        data={"path": str(target), "bytes": target.stat().st_size},
    )


@registry.register(
    "write_file",
    "Write text to a file in the workspace, creating parent directories as needed. "
    "Overwrites by default; pass append=true to add to the end instead.",
    required(
        obj(
            path={"type": "string", "description": "Path relative to the workspace"},
            content={"type": "string", "description": "Text to write"},
            append={"type": "boolean", "description": "Append instead of overwrite"},
        ),
        "path",
        "content",
    ),
    dangerous=True,
)
def write_file(ctx: ToolContext, path: str, content: str, append: bool = False) -> ToolResult:
    try:
        target = ctx.resolve_path(path)
    except PermissionError as exc:
        return ToolResult.error(str(exc))
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with target.open("a" if append else "w", encoding="utf-8") as handle:
            handle.write(content)
    except OSError as exc:
        return ToolResult.error(f"could not write {path}: {exc}")
    verb = "Appended to" if append else "Wrote"
    return ToolResult(
        content=f"{verb} {path} ({len(content)} chars).",
        data={"path": str(target), "bytes": target.stat().st_size},
    )


@registry.register(
    "list_dir",
    "List the contents of a workspace directory.",
    obj(path={"type": "string", "description": "Directory relative to the workspace"}),
)
def list_dir(ctx: ToolContext, path: str = ".") -> ToolResult:
    try:
        target = ctx.resolve_path(path)
    except PermissionError as exc:
        return ToolResult.error(str(exc))
    if not target.is_dir():
        return ToolResult.error(f"{path} is not a directory")
    entries = []
    for item in sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name.lower())):
        stat = item.stat()
        entries.append(
            {
                "name": item.name + ("/" if item.is_dir() else ""),
                "bytes": stat.st_size if item.is_file() else None,
                "modified": dt.datetime.fromtimestamp(
                    stat.st_mtime, tz=dt.timezone.utc
                ).astimezone().isoformat(timespec="seconds"),
            }
        )
    if not entries:
        return ToolResult(content=f"{path} is empty.", data={"entries": []})
    listing = "\n".join(
        f"  {entry['name']:<40} {_size(entry['bytes'])}" for entry in entries
    )
    return ToolResult(content=f"{path}:\n{listing}", data={"entries": entries})


@registry.register(
    "current_time",
    "Get the current local date and time. Your training data has a cutoff; this "
    "does not. Check it before reasoning about anything date-dependent.",
    obj(),
)
def current_time() -> ToolResult:
    now = dt.datetime.now().astimezone()
    return ToolResult(
        content=now.strftime("%A, %d %B %Y, %H:%M:%S %Z"),
        data={"iso": now.isoformat(), "timestamp": now.timestamp()},
    )


def _sandboxed(ctx: ToolContext, argv: list[str], workspace: Path) -> tuple[list[str], str]:
    """Wrap a command for isolation. Returns (argv, the sandbox actually used)."""
    sandbox = resolve(ctx.settings)
    wrapped = wrap(
        argv,
        sandbox=sandbox,
        workspace=workspace,
        readable=ctx.settings.tools.sandbox_readable,
        network=ctx.settings.tools.sandbox_network,
    )
    return wrapped, sandbox.kind


async def _run(
    argv: list[str], *, cwd: Path, timeout: int
) -> tuple[int, str, str, bool]:
    """Run a subprocess with a hard timeout. Returns (code, stdout, stderr, timed_out)."""
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        # Keep tools from wedging on an interactive pager.
        "PAGER": "cat",
        "GIT_PAGER": "cat",
    }
    process = await asyncio.create_subprocess_exec(
        *argv,
        cwd=str(cwd),
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        stdin=asyncio.subprocess.DEVNULL,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
        timed_out = False
    except asyncio.TimeoutError:
        process.kill()
        stdout, stderr = await process.communicate()
        timed_out = True
    return (
        process.returncode if process.returncode is not None else -1,
        stdout.decode("utf-8", "replace"),
        stderr.decode("utf-8", "replace"),
        timed_out,
    )


def _process_result(
    result: tuple[int, str, str, bool], *, label: str, limit: int, sandbox: str = "none"
) -> ToolResult:
    code, stdout, stderr, timed_out = result
    parts = []
    if stdout.strip():
        parts.append(f"stdout:\n{_clip(stdout)}")
    if stderr.strip():
        parts.append(f"stderr:\n{_clip(stderr)}")
    if timed_out:
        parts.append(f"[killed after {limit}s]")
    if not parts:
        parts.append(f"(no output, exit code {code})")
    body = "\n\n".join(parts)
    return ToolResult(
        content=body,
        ok=code == 0 and not timed_out,
        data={
            "exit_code": code,
            "timed_out": timed_out,
            "tool": label,
            "sandbox": sandbox,
        },
    )


def _clip(text: str) -> str:
    if len(text) <= MAX_OUTPUT:
        return text.rstrip()
    half = MAX_OUTPUT // 2
    return f"{text[:half]}\n\n...[{len(text) - MAX_OUTPUT} chars elided]...\n\n{text[-half:]}"


def _size(value: int | None) -> str:
    if value is None:
        return "<dir>"
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f}{unit}" if unit == "B" else f"{value:.1f}{unit}"
        value /= 1024
    return f"{value}B"
