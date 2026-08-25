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

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class SandboxUnavailable(RuntimeError):
    """No sandbox is installed and the config demands one."""


@dataclass
class Sandbox:
    kind: str          # "bubblewrap" | "firejail" | "none"
    binary: str = ""

    @property
    def active(self) -> bool:
        return self.kind != "none"

    def describe(self) -> str:
        if not self.active:
            return "none (code runs directly as your user)"
        return f"{self.kind} ({self.binary})"


def detect() -> Sandbox:
    """Find an available sandbox, preferring bubblewrap."""
    for kind, name in (("bubblewrap", "bwrap"), ("firejail", "firejail")):
        binary = shutil.which(name)
        if binary:
            return Sandbox(kind=kind, binary=binary)
    return Sandbox(kind="none")


def resolve(settings: Any) -> Sandbox:
    """The sandbox to use, honouring the configured mode."""
    mode = getattr(settings.tools, "sandbox", "auto")
    if mode == "off":
        return Sandbox(kind="none")
    found = detect()
    if mode == "require" and not found.active:
        raise SandboxUnavailable(
            "tools.sandbox is \"require\" but neither bubblewrap nor firejail is "
            "installed. Install one (apt install bubblewrap), or set "
            "tools.sandbox = \"auto\"."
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
    }
