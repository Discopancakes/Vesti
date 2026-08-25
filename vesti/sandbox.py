"""Isolating code the model wrote.

`run_python` and `shell` execute whatever the model produced, as you, with your
files and your credentials. That is the point of the tools, and it is also the
scariest thing in the project: a misread instruction can delete the wrong
directory, and a fetched web page can contain text aimed at making that happen.

So when a sandbox is available, use it. This wraps the command in bubblewrap or
firejail: the workspace stays writable, the rest of the filesystem is read-only
or hidden, and a fresh /tmp and PID namespace mean a runaway process cannot see
or signal anything else.

It is `auto` by default -- used when present, skipped with a note when not,
because silently running unsandboxed while claiming isolation would be worse
than not offering it. Set `sandbox = "require"` to refuse instead.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger("vesti.sandbox")


class SandboxUnavailable(RuntimeError):
    """No sandbox is installed and the config demands one."""


@dataclass
class Sandbox:
    kind: str          # "bubblewrap" | "firejail" | "none"
    binary: str = ""
    # Set when the binary exists but cannot actually run here.
    broken: str = ""

    @property
    def active(self) -> bool:
        return self.kind != "none"

    def describe(self) -> str:
        if not self.active:
            if self.broken:
                return f"none ({self.broken})"
            return "none (code runs directly as your user)"
        return f"{self.kind} ({self.binary})"


# Probing spawns a process, so remember the answer per (binary, network) pair.
_probe_cache: dict[tuple[str, str, bool], str] = {}


def probe(kind: str, binary: str, *, network: bool = True) -> str:
    """Check that a sandbox actually works here. Returns "" if it does.

    Installed is not the same as usable. Unprivileged user namespaces are
    restricted by default on Ubuntu 23.10+, inside unprivileged containers, and
    on hardened kernels -- bubblewrap is present and every invocation fails
    with "setting up uid map: Permission denied". Without this check Vesti
    would wrap every command and break all code execution with a message the
    user cannot act on.
    """
    key = (kind, binary, network)
    if key in _probe_cache:
        return _probe_cache[key]

    with tempfile.TemporaryDirectory() as scratch:
        argv = wrap(
            ["true"],
            sandbox=Sandbox(kind=kind, binary=binary),
            workspace=Path(scratch),
            network=network,
        )
        try:
            result = subprocess.run(
                argv, capture_output=True, timeout=15, check=False
            )
            reason = (
                ""
                if result.returncode == 0
                else _explain(result.stderr.decode("utf-8", "replace").strip())
            )
        except (OSError, subprocess.SubprocessError) as exc:
            reason = f"{kind} could not be started: {exc}"

    _probe_cache[key] = reason
    if reason:
        # Logged here rather than in detect(), which runs on every tool call.
        log.warning("%s is installed but unusable: %s", kind, reason)
    return reason


def _explain(stderr: str) -> str:
    """Turn a sandbox failure into something the user can act on."""
    lowered = stderr.lower()
    if "uid map" in lowered or "user namespace" in lowered or "clone" in lowered:
        return (
            "unprivileged user namespaces are disabled on this system, so the "
            "sandbox cannot start. Enable them with "
            "`sudo sysctl -w kernel.unprivileged_userns_clone=1` (and on Ubuntu "
            "23.10+ `sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0`), "
            "or run Vesti in a container with the right privileges"
        )
    if "rtm_newaddr" in lowered or "loopback" in lowered:
        return "network isolation is not permitted on this system"
    return f"the sandbox failed to start: {stderr[:200]}"


def detect(*, network: bool = True) -> Sandbox:
    """Find a sandbox that is installed *and* actually works here."""
    broken = ""
    for kind, name in (("bubblewrap", "bwrap"), ("firejail", "firejail")):
        binary = shutil.which(name)
        if not binary:
            continue
        reason = probe(kind, binary, network=network)
        if not reason:
            return Sandbox(kind=kind, binary=binary)
        broken = broken or f"{kind} is installed but unusable: {reason}"
    return Sandbox(kind="none", broken=broken)


def reset_probe_cache() -> None:
    """Forget probe results. For tests, and after changing system settings."""
    _probe_cache.clear()


def resolve(settings: Any) -> Sandbox:
    """The sandbox to use, honouring the configured mode."""
    mode = getattr(settings.tools, "sandbox", "auto")
    if mode == "off":
        return Sandbox(kind="none")

    found = detect(network=getattr(settings.tools, "sandbox_network", True))
    if mode == "require" and not found.active:
        if found.broken:
            raise SandboxUnavailable(
                f'No usable sandbox, and tools.sandbox is "require": {found.broken}. '
                'Fix that, or set tools.sandbox = "auto" to run without isolation.'
            )
        raise SandboxUnavailable(
            'tools.sandbox is "require" but neither bubblewrap nor firejail is '
            "installed. Install one (apt install bubblewrap), or set "
            'tools.sandbox = "auto".'
        )
    return found


def runtime_paths(executable: str | None = None) -> list[Path]:
    """Paths a Python interpreter needs in order to start at all.

    A virtualenv lives outside /usr, so binding only the system directories
    produces a sandbox that cannot run the very interpreter it was asked to
    run. Include the interpreter's own prefixes.
    """
    import sys

    candidates = {Path(sys.prefix), Path(sys.base_prefix)}
    if executable:
        candidates.add(Path(executable).resolve().parent)
    candidates.add(Path(sys.executable).resolve().parent)
    return sorted({path for path in candidates if path.exists()})


def wrap(
    argv: list[str],
    *,
    sandbox: Sandbox,
    workspace: Path,
    readable: list[str] | None = None,
    network: bool = True,
) -> list[str]:
    """Wrap a command so it runs isolated. Returns argv unchanged if inactive."""
    if not sandbox.active:
        return argv

    workspace = workspace.resolve()
    extra = [Path(path).expanduser().resolve() for path in (readable or [])]
    # Whatever we are launching has to be reachable inside the sandbox.
    extra.extend(runtime_paths(argv[0] if argv else None))
    extra = sorted(set(extra))

    if sandbox.kind == "bubblewrap":
        command = [
            sandbox.binary,
            "--die-with-parent",
            "--unshare-pid",
            "--unshare-uts",
            "--unshare-ipc",
            "--new-session",
            # A read-only view of the system, so interpreters and libraries
            # still work but nothing can be modified.
            "--ro-bind", "/usr", "/usr",
            "--ro-bind-try", "/lib", "/lib",
            "--ro-bind-try", "/lib64", "/lib64",
            "--ro-bind-try", "/bin", "/bin",
            "--ro-bind-try", "/sbin", "/sbin",
            "--ro-bind-try", "/etc/ssl", "/etc/ssl",
            "--ro-bind-try", "/etc/resolv.conf", "/etc/resolv.conf",
            "--ro-bind-try", "/etc/ca-certificates", "/etc/ca-certificates",
            "--proc", "/proc",
            "--dev", "/dev",
            "--tmpfs", "/tmp",
            # The one writable place.
            "--bind", str(workspace), str(workspace),
            "--chdir", str(workspace),
        ]
        for path in extra:
            command += ["--ro-bind-try", str(path), str(path)]
        if not network:
            command.append("--unshare-net")
        return [*command, "--", *argv]

    # firejail: less granular, but widely packaged.
    command = [
        sandbox.binary,
        "--quiet",
        "--noprofile",
        "--private-tmp",
        "--nogroups",
        "--nonewprivs",
        "--caps.drop=all",
        "--seccomp",
        f"--whitelist={workspace}",
        f"--read-write={workspace}",
    ]
    for path in extra:
        command.append(f"--read-only={path}")
    if not network:
        command.append("--net=none")
    return [*command, *argv]


def status(settings: Any) -> dict[str, Any]:
    mode = getattr(settings.tools, "sandbox", "auto")
    try:
        sandbox = resolve(settings)
    except SandboxUnavailable as exc:
        return {"mode": mode, "active": False, "kind": "none", "error": str(exc)}
    return {
        "mode": mode,
        "active": sandbox.active,
        "kind": sandbox.kind,
        "detail": sandbox.describe(),
        # Present but unusable is the case worth surfacing loudly: the user
        # installed a sandbox and is not getting one.
        "broken": sandbox.broken,
    }
