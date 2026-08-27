"""Loading a config file off disk.

The BOM case is the one that bit for real: `Set-Content -Encoding UTF8` means
"with BOM" in Windows PowerShell 5.1 and "without" in PowerShell 7, so the same
setup script produced a file that worked from one shell and failed from the
other -- with a parser error pointing at line 1 column 1 and saying nothing
about encoding.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from vesti.config import load_settings

CONFIG = """\
[models]
chat = "test-chat-model"
fast = "test-fast-model"

[server]
port = 9123
"""


def test_reads_a_plain_utf8_file(tmp_path: Path) -> None:
    path = tmp_path / "vesti.toml"
    path.write_text(CONFIG, encoding="utf-8")

    settings = load_settings(path)

    assert settings.models.chat == "test-chat-model"
    assert settings.server.port == 9123


def test_reads_a_file_with_a_utf8_bom(tmp_path: Path) -> None:
    path = tmp_path / "vesti.toml"
    path.write_text(CONFIG, encoding="utf-8-sig")
    assert path.read_bytes().startswith(b"\xef\xbb\xbf"), "fixture should have a BOM"

    settings = load_settings(path)

    assert settings.models.chat == "test-chat-model"
    assert settings.server.port == 9123


def test_missing_file_falls_back_to_defaults(tmp_path: Path) -> None:
    settings = load_settings(tmp_path / "nope.toml")

    assert settings.models.chat  # whatever the default is, it is set
    assert settings.server.port


def test_environment_wins_over_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "vesti.toml"
    path.write_text(CONFIG, encoding="utf-8")
    monkeypatch.setenv("VESTI_MODELS__CHAT", "from-the-environment")

    settings = load_settings(path)

    assert settings.models.chat == "from-the-environment"
    assert settings.models.fast == "test-fast-model"  # the file still supplies the rest
