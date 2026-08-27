"""Isolating model-written code."""

import pytest

from vesti.sandbox import Sandbox, SandboxUnavailable, resolve, status, wrap
from vesti.tools import ToolContext, registry


def test_off_means_off(settings):
    settings.tools.sandbox = "off"
    assert resolve(settings).active is False


def test_auto_degrades_when_nothing_is_installed(settings, monkeypatch):
    """Silently running unsandboxed is bad; refusing to run at all is worse."""
    settings.tools.sandbox = "auto"
    monkeypatch.setattr(
        "vesti.sandbox.detect", lambda **kwargs: Sandbox(kind="none")
    )
    assert resolve(settings).active is False


def test_require_refuses_when_nothing_is_installed(settings, monkeypatch):
    settings.tools.sandbox = "require"
    monkeypatch.setattr(
        "vesti.sandbox.detect", lambda **kwargs: Sandbox(kind="none")
    )
    with pytest.raises(SandboxUnavailable, match="bubblewrap"):
        resolve(settings)


def test_wrap_is_a_noop_without_a_sandbox(tmp_path):
    argv = ["python", "-c", "print(1)"]
    assert wrap(argv, sandbox=Sandbox(kind="none"), workspace=tmp_path) == argv


def test_bubblewrap_binds_the_workspace_writable_and_the_rest_read_only(tmp_path):
    argv = wrap(
        ["python", "script.py"],
        sandbox=Sandbox(kind="bubblewrap", binary="/usr/bin/bwrap"),
        workspace=tmp_path,
    )
    assert argv[0] == "/usr/bin/bwrap"
    joined = " ".join(argv)
    assert f"--bind {tmp_path.resolve()} {tmp_path.resolve()}" in joined
    assert "--ro-bind /usr /usr" in joined
    assert "--unshare-pid" in argv
    assert argv[-2:] == ["python", "script.py"]
    assert "--" in argv, "the command must be separated from bwrap's own flags"


def test_bubblewrap_can_cut_the_network(tmp_path):
    argv = wrap(
        ["python"],
        sandbox=Sandbox(kind="bubblewrap", binary="bwrap"),
        workspace=tmp_path,
        network=False,
    )
    assert "--unshare-net" in argv


def test_network_is_allowed_by_default(tmp_path):
    argv = wrap(
        ["python"], sandbox=Sandbox(kind="bubblewrap", binary="bwrap"), workspace=tmp_path
    )
    assert "--unshare-net" not in argv


def test_extra_readable_paths_are_mounted(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    argv = wrap(
        ["python"],
        sandbox=Sandbox(kind="bubblewrap", binary="bwrap"),
        workspace=tmp_path,
        readable=[str(notes)],
    )
    assert str(notes.resolve()) in " ".join(argv)


def test_firejail_wrapping(tmp_path):
    argv = wrap(
        ["sh", "-c", "ls"],
        sandbox=Sandbox(kind="firejail", binary="/usr/bin/firejail"),
        workspace=tmp_path,
        network=False,
    )
    assert argv[0] == "/usr/bin/firejail"
    assert f"--read-write={tmp_path.resolve()}" in argv
    assert "--net=none" in argv
    assert argv[-3:] == ["sh", "-c", "ls"]


def test_status_reports_what_is_in_use(settings):
    settings.tools.sandbox = "off"
    report = status(settings)
    assert report["mode"] == "off" and report["active"] is False


def test_status_reports_the_error_for_require(settings, monkeypatch):
    settings.tools.sandbox = "require"
    monkeypatch.setattr(
        "vesti.sandbox.detect", lambda **kwargs: Sandbox(kind="none")
    )
    report = status(settings)
    assert report["active"] is False and "require" in report["error"]


# ---- through the tools --------------------------------------------------


async def test_python_still_runs_with_no_sandbox_available(settings, monkeypatch):
    """auto must degrade to running directly, not refuse."""
    settings.tools.sandbox = "auto"
    monkeypatch.setattr(
        "vesti.sandbox.detect", lambda **kwargs: Sandbox(kind="none")
    )

    ctx = ToolContext(settings=settings)
    result = await registry.get("run_python").run(ctx, code="print(6*7)")
    assert result.ok and "42" in result.content
    assert result.data["sandbox"] == "none"


async def test_python_refuses_when_a_sandbox_is_required_but_missing(
    settings, monkeypatch
):
    settings.tools.sandbox = "require"
    monkeypatch.setattr(
        "vesti.sandbox.detect", lambda **kwargs: Sandbox(kind="none")
    )

    ctx = ToolContext(settings=settings)
    result = await registry.get("run_python").run(ctx, code="print(1)")
    assert not result.ok and "bubblewrap" in result.content


async def test_shell_refuses_when_a_sandbox_is_required_but_missing(
    settings, monkeypatch
):
    settings.tools.allow_shell = True
    settings.tools.sandbox = "require"
    monkeypatch.setattr(
        "vesti.sandbox.detect", lambda **kwargs: Sandbox(kind="none")
    )

    ctx = ToolContext(settings=settings)
    result = await registry.get("shell").run(ctx, command="echo hi")
    assert not result.ok and "sandbox" in result.content.lower()


async def test_the_sandbox_used_is_reported_in_the_result(settings, monkeypatch):
    """The UI and the user should be able to see whether it was isolated."""
    settings.tools.sandbox = "off"
    ctx = ToolContext(settings=settings)
    result = await registry.get("run_python").run(ctx, code="print('x')")
    assert result.data["sandbox"] == "none"


# ---- against a real sandbox, when one actually works --------------------

from vesti.sandbox import detect

# Installed is not the same as usable: CI runners and unprivileged containers
# restrict user namespaces, so bwrap exists and every invocation fails.
_working = detect()
needs_sandbox = pytest.mark.skipif(
    not _working.active,
    reason=f"no usable sandbox here ({_working.broken or 'none installed'})",
)
# Network isolation needs a further privilege, restricted separately.
_net = detect(network=False)
needs_net_isolation = pytest.mark.skipif(
    not _net.active, reason="network isolation is not permitted here"
)


@needs_sandbox
async def test_sandboxed_python_actually_runs(settings):
    """The interpreter must be reachable inside the sandbox.

    A virtualenv lives outside /usr, so binding only the system directories
    produces a sandbox that cannot start the interpreter it was asked to run.
    """
    settings.tools.sandbox = "require"
    ctx = ToolContext(settings=settings)
    result = await registry.get("run_python").run(ctx, code="print(6 * 7)")

    assert result.ok, result.content
    assert "42" in result.content
    assert result.data["sandbox"] == "bubblewrap"


@needs_sandbox
async def test_the_workspace_stays_writable_inside_the_sandbox(settings):
    settings.tools.sandbox = "require"
    ctx = ToolContext(settings=settings)
    result = await registry.get("run_python").run(
        ctx, code="open('inside.txt', 'w').write('ok'); print('wrote')"
    )
    assert result.ok, result.content
    assert (ctx.workspace / "inside.txt").read_text() == "ok"


@needs_sandbox
async def test_files_outside_the_workspace_are_not_readable(settings, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("private")
    settings.tools.sandbox = "require"

    ctx = ToolContext(settings=settings)
    result = await registry.get("run_python").run(
        ctx, code=f"print(open({str(secret)!r}).read())"
    )
    assert not result.ok
    assert "private" not in result.content


@needs_sandbox
async def test_writes_outside_the_workspace_never_reach_the_host(settings, tmp_path):
    """A write to an unbound path lands in the throwaway namespace, not on disk.

    It may appear to succeed inside the sandbox; what matters is that nothing
    changes outside it.
    """
    target = tmp_path / "should-not-appear.txt"
    settings.tools.sandbox = "require"

    ctx = ToolContext(settings=settings)
    await registry.get("run_python").run(
        ctx,
        code=f"\ntry:\n    open({str(target)!r}, 'w').write('escaped')\nexcept Exception as e:\n    print(e)\n",
    )
    assert not target.exists(), "the host filesystem was modified"


@needs_sandbox
@needs_net_isolation
async def test_the_network_can_be_cut(settings):
    settings.tools.sandbox = "require"
    settings.tools.sandbox_network = False
    ctx = ToolContext(settings=settings)

    result = await registry.get("run_python").run(
        ctx,
        code=(
            "import socket\n"
            "try:\n"
            "    socket.create_connection(('1.1.1.1', 53), timeout=3)\n"
            "    print('CONNECTED')\n"
            "except OSError as e:\n"
            "    print('BLOCKED')\n"
        ),
    )
    assert "BLOCKED" in result.content


# ---- installed is not the same as usable -------------------------------


def test_a_sandbox_that_cannot_start_is_not_used(monkeypatch):
    """The failure mode this guards is severe: a sandbox that is present but
    non-functional would wrap every command and break all code execution."""
    import subprocess

    from vesti import sandbox as sandbox_module

    class Failed:
        returncode = 1
        stdout = b""
        stderr = b"bwrap: setting up uid map: Permission denied"

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Failed())
    monkeypatch.setattr(sandbox_module.shutil, "which", lambda name: f"/usr/bin/{name}")
    sandbox_module.reset_probe_cache()

    found = sandbox_module.detect()
    assert found.active is False
    assert "user namespaces" in found.broken
    sandbox_module.reset_probe_cache()


def test_the_explanation_is_actionable(monkeypatch):
    from vesti.sandbox import _explain

    message = _explain("bwrap: setting up uid map: Permission denied")
    assert "sysctl" in message and "unprivileged_userns" in message


def test_auto_falls_back_when_the_sandbox_is_broken(settings, monkeypatch):
    import subprocess

    from vesti import sandbox as sandbox_module

    class Failed:
        returncode = 1
        stdout = b""
        stderr = b"bwrap: setting up uid map: Permission denied"

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Failed())
    monkeypatch.setattr(sandbox_module.shutil, "which", lambda name: f"/usr/bin/{name}")
    sandbox_module.reset_probe_cache()

    settings.tools.sandbox = "auto"
    assert sandbox_module.resolve(settings).active is False

    settings.tools.sandbox = "require"
    with pytest.raises(sandbox_module.SandboxUnavailable, match="user namespaces"):
        sandbox_module.resolve(settings)
    sandbox_module.reset_probe_cache()


def test_the_probe_result_is_cached(monkeypatch):
    """Probing spawns a process; doing it per tool call would be absurd."""
    import subprocess

    from vesti import sandbox as sandbox_module

    calls = []

    class Ok:
        returncode = 0
        stdout = b""
        stderr = b""

    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: (calls.append(1), Ok())[1]
    )
    sandbox_module.reset_probe_cache()

    sandbox_module.probe("bubblewrap", "/usr/bin/bwrap")
    sandbox_module.probe("bubblewrap", "/usr/bin/bwrap")
    sandbox_module.probe("bubblewrap", "/usr/bin/bwrap")
    assert len(calls) == 1
    sandbox_module.reset_probe_cache()
