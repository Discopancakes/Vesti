"""Configuration for Vesti.

Everything is local-first: the defaults assume an Ollama daemon on this machine
and nothing ever leaves it. Settings come from (in increasing priority):
built-in defaults -> vesti.toml -> environment variables (VESTI_* prefix).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import tomllib
from pydantic import BaseModel, Field

Backend = Literal["ollama", "openai"]

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "vesti.toml"


class ModelSettings(BaseModel):
    """Which local models to use for which job.

    They can all be the same model; splitting them lets you pair a big chat
    model with a small, fast one for titles/routing so the UI stays snappy.
    """

    chat: str = "qwen2.5:14b-instruct"
    fast: str = "qwen2.5:3b-instruct"
    embed: str = "nomic-embed-text"
    vision: str = "qwen2.5vl:7b"
    code: str = ""  # falls back to `chat` when empty

    def resolve(self, role: str) -> str:
        value = getattr(self, role, "") or self.chat
        return value


class SamplingSettings(BaseModel):
    temperature: float = 0.8
    top_p: float = 0.95
    top_k: int = 40
    repeat_penalty: float = 1.05
    num_ctx: int = 16384
    max_tokens: int = 2048
    stop: list[str] = Field(default_factory=list)


class ToolSettings(BaseModel):
    enabled: list[str] = Field(
        default_factory=lambda: [
            "web_search",
            "fetch_url",
            "run_python",
            "read_file",
            "write_file",
            "list_dir",
            "shell",
            "remember",
            "recall",
            "current_time",
        ]
    )
    max_iterations: int = 8
    # Filesystem tools are confined to these roots. "~" expands.
    workspace: str = "~/vesti-workspace"
    allow_shell: bool = False
    shell_timeout: int = 30
    python_timeout: int = 30
    # SearXNG is the recommended fully-local search backend.
    searxng_url: str = "http://localhost:8888"
    search_backend: Literal["searxng", "duckduckgo", "none"] = "searxng"
    max_fetch_bytes: int = 400_000


class MemorySettings(BaseModel):
    enabled: bool = True
    db_path: str = "~/.vesti/vesti.db"
    # How many memories to inject into the system prompt per turn.
    recall_top_k: int = 6
    # Cosine similarity floor for a memory to be considered relevant.
    min_similarity: float = 0.35
    # Summarize + archive a conversation once it exceeds this many messages.
    compact_after_messages: int = 40


class VoiceSettings(BaseModel):
    enabled: bool = False
    whisper_model: str = "base.en"
    piper_voice: str = "en_US-amy-medium"


class ServerSettings(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8080
    # Empty means no auth: fine on localhost, set it if you expose the port.
    api_key: str = ""


class RouterSettings(BaseModel):
    """Pick the best installed model per task instead of always using one."""

    enabled: bool = True
    # Ask the fast model to categorise requests the heuristics call "general".
    use_llm: bool = False
    # Hard overrides, e.g. prefer = { code = "qwen2.5-coder:32b" }
    prefer: dict[str, str] = Field(default_factory=dict)
    # Show which model handled each turn in the UI.
    explain: bool = True


class TelegramSettings(BaseModel):
    """Optional Telegram bridge.

    Long polling, so your PC stays behind NAT -- no port forwarding, no public
    hostname, no webhook. Note that this is the one part of Vesti that is not
    local: message text travels through Telegram's servers to reach you.
    """

    enabled: bool = False
    token: str = ""
    # Numeric user ids or @usernames allowed to talk to the bot. Empty means the
    # first person to message it claims the bot and is written into the config.
    allowed_users: list[str] = Field(default_factory=list)
    # In groups, only answer when mentioned or replied to.
    group_requires_mention: bool = True
    # Seconds between message edits while streaming (Telegram rate-limits edits).
    edit_interval: float = 1.6
    persona: str = ""  # falls back to the global persona


class Settings(BaseModel):
    backend: Backend = "ollama"
    ollama_url: str = "http://localhost:11434"
    # Any OpenAI-compatible server: llama.cpp --server, LM Studio, vLLM, TGI.
    openai_base_url: str = "http://localhost:8000/v1"
    openai_api_key: str = "local"
    persona: str = "grok"
    request_timeout: float = 300.0
    # Drop .py files here to add tools. See `vesti plugin new`.
    plugins_dir: str = "~/.vesti/plugins"

    models: ModelSettings = Field(default_factory=ModelSettings)
    sampling: SamplingSettings = Field(default_factory=SamplingSettings)
    tools: ToolSettings = Field(default_factory=ToolSettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    voice: VoiceSettings = Field(default_factory=VoiceSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)
    telegram: TelegramSettings = Field(default_factory=TelegramSettings)
    router: RouterSettings = Field(default_factory=RouterSettings)

    @property
    def workspace_path(self) -> Path:
        path = Path(self.tools.workspace).expanduser()
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def db_path(self) -> Path:
        path = Path(self.memory.db_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        return path


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _env_overrides() -> dict[str, Any]:
    """Read VESTI_* env vars. Nesting uses `__`, e.g. VESTI_MODELS__CHAT."""
    overrides: dict[str, Any] = {}
    for key, raw in os.environ.items():
        if not key.startswith("VESTI_"):
            continue
        path = key[len("VESTI_") :].lower().split("__")
        cursor = overrides
        for part in path[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[path[-1]] = _coerce(raw)
    return overrides


def _coerce(raw: str) -> Any:
    lowered = raw.strip().lower()
    if lowered in {"true", "yes", "on"}:
        return True
    if lowered in {"false", "no", "off"}:
        return False
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    if raw.startswith("[") and raw.endswith("]"):
        inner = raw[1:-1].strip()
        return [item.strip().strip("\"'") for item in inner.split(",") if item.strip()]
    return raw


def load_settings(path: str | Path | None = None) -> Settings:
    """Load settings from a TOML file plus environment overrides."""
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    data: dict[str, Any] = {}
    if config_path.exists():
        with config_path.open("rb") as handle:
            data = tomllib.load(handle)
    data = _deep_merge(data, _env_overrides())
    return Settings.model_validate(data)


_cached: Settings | None = None


def get_settings(reload: bool = False) -> Settings:
    global _cached
    if _cached is None or reload:
        _cached = load_settings()
    return _cached
