# Vesti

A Grok-style AI assistant that runs entirely on your own hardware. Your models, your
machine, your data. No API keys, no subscription, no telemetry.

- **Web app you can install on your iPhone** — add to home screen, opens fullscreen like
  a native app. No App Store, no developer account, no sideloading.
- **Telegram bot** — talk to it from anywhere. Long polling, so no port forwarding.
- **Terminal client** — `vesti chat` over SSH.
- **Picks the best model per task** — code goes to a coder model, maths to a reasoning
  model, images to a vision model, "hey" to something small and instant.
- **Tools** — web search, Python execution, file read/write, shell, long-term memory.
- **Remembers you** — durable facts stored locally with semantic recall.
- **Extensible without limit** — drop a `.py` file in the plugins directory and it has a
  new capability.

---

## Quick start

```bash
git clone <your-repo> vesti && cd vesti
./scripts/setup.sh          # installs deps, pulls models, checks everything
./.venv/bin/vesti serve
```

Open <http://localhost:8080>.

If you'd rather do it by hand:

```bash
python3 -m venv .venv && ./.venv/bin/pip install -e .

# The model server. Anything Ollama-compatible works.
ollama serve
ollama pull qwen2.5:14b-instruct    # chat
ollama pull qwen2.5:3b-instruct     # fast: titles, routing, small talk
ollama pull nomic-embed-text        # long-term memory

./.venv/bin/vesti serve
```

`vesti doctor` tells you exactly what is missing and the command to fix it.

---

## Install it on your iPhone

Vesti is a PWA, so your phone treats it as a real app — its own icon, fullscreen, no
Safari chrome — without the App Store being involved.

**1. Make your PC reachable from your phone.**

Easiest and safest is [Tailscale](https://tailscale.com): install it on both devices and
they get private IPs that work anywhere, including off your home network.

```toml
# vesti.toml
[server]
host = "0.0.0.0"           # listen on the network, not just this machine
api_key = "pick-something" # anyone who can reach the port can use your models
```

Or plain LAN: find your PC's local IP (`ip addr` / `ipconfig`) and use that. Phone and PC
must be on the same Wi-Fi.

**2. On your iPhone**, open Safari (it must be Safari — Chrome on iOS can't install PWAs)
and go to `http://<your-pc-ip>:8080`.

**3. Share → Add to Home Screen.**

That's it. It launches fullscreen with its own icon, keeps your conversations, and
respects the notch and home indicator.

> **iOS caveat:** Apple only allows service workers over HTTPS or on `localhost`. Over
> plain HTTP the app still installs and works fine — you just don't get the offline
> shell. Tailscale + a certificate (`tailscale cert`) gets you HTTPS if you want the
> full experience.

---

## Telegram

Talk to it from anywhere, including group chats.

1. Message [@BotFather](https://t.me/botfather) on Telegram, send `/newbot`, follow the
   prompts, and copy the token it gives you.
2. Put it in `vesti.toml`:

```toml
[telegram]
enabled = true
token = "123456:ABC-your-token-here"
allowed_users = []   # empty: the first person to message the bot claims it
```

3. Run it:

```bash
vesti telegram
```

Message your bot. It answers with the same models, memory, and tools as the web app.
In group chats it stays quiet unless you `@mention` it or reply to it.

Commands: `/new`, `/persona <name>`, `/tools`, `/memories`, `/forget <id>`, `/status`.

> Everything else in Vesti stays on your machine. Telegram is the exception: message
> text travels through Telegram's servers to reach your phone. The models and your
> memory never leave home, but the conversation itself does. If that bothers you, use
> the PWA over Tailscale instead — same access from anywhere, nothing in the middle.

---

## Picking the best model for each task

You rarely have one model that's best at everything. A 32B coder writes better code than
a general 70B; a reasoning model solves the maths problem a chat model fumbles; a 3B
answers "what time is it" instantly while a 70B makes you wait.

Vesti looks at what you have installed, works out what each request needs, and routes
accordingly:

```bash
$ vesti models
installed:
  deepseek-r1:14b
  llama3.1:8b
  nomic-embed-text
  qwen2.5-coder:32b
  qwen2.5vl:7b

routing:
  code       qwen2.5-coder:32b
  reasoning  deepseek-r1:14b
  vision     qwen2.5vl:7b
  research   llama3.1:8b
  fast       llama3.1:8b
  general    llama3.1:8b
```

The more models you pull, the better routing gets — it only ever chooses from what's
actually installed, and falls back to your configured default when nothing fits.
Each answer is tagged in the UI with the model that produced it.

Worth pulling:

```bash
ollama pull qwen2.5-coder:14b   # code
ollama pull deepseek-r1:14b     # maths, logic, step-by-step reasoning
ollama pull qwen2.5vl:7b        # images
ollama pull command-r:35b       # research and summarising sources
```

Override it whenever you like:

```toml
[router]
enabled = true
use_llm = false          # true: let the fast model classify ambiguous requests

[router.prefer]
code = "qwen2.5-coder:32b"
```

---

## Tools

| Tool | What it does |
| --- | --- |
| `web_search` | Search the web (SearXNG locally, or DuckDuckGo) |
| `fetch_url` | Fetch a page and extract readable text |
| `run_python` | Execute Python and return the output |
| `shell` | Run a shell command (off by default) |
| `read_file` / `write_file` / `list_dir` | Files, confined to the workspace |
| `remember` / `recall` / `forget` | Long-term memory |
| `current_time` | The current date and time |

File tools are confined to `tools.workspace` (`~/vesti-workspace` by default) and
path traversal is refused. Python and shell run with a wall-clock timeout. The shell
tool stays off until you set `allow_shell = true` — it's your machine, but that should
be a decision rather than a default.

### Fully local search

Web search defaults to [SearXNG](https://docs.searxng.org/), which you run yourself so
queries never leave your network:

```bash
docker run -d --name searxng -p 8888:8080 \
  -v "${PWD}/searxng:/etc/searxng" searxng/searxng
```

Then set `search_backend = "searxng"` (the default). Not ready for that yet? Set
`search_backend = "duckduckgo"` — no setup, but your queries go to DuckDuckGo.

---

## Adding new capabilities

There's no ceiling here. A plugin is a Python file that registers a tool:

```bash
vesti plugin new spotify
```

That writes a working starter into `~/.vesti/plugins/spotify.py`:

```python
from vesti.tools import ToolContext, ToolResult, obj, registry, required

@registry.register(
    "spotify",
    "Play something on the living-room speaker.",
    required(obj(query={"type": "string", "description": "What to play"}), "query"),
)
async def spotify(ctx: ToolContext, query: str) -> ToolResult:
    ...
    return ToolResult(content=f"Playing {query}.")
```

Add `"spotify"` to `tools.enabled` in `vesti.toml`, restart, and the model can use it.
Inside a tool you get `ctx.settings`, `ctx.workspace`, `ctx.memory`, and `ctx.backend`
(for a nested model call).

A plugin that fails to import is reported and skipped — one broken file never stops
Vesti from starting. `vesti plugin list` shows what loaded and what didn't.

---

## Personas

`grok` (default) is direct, funny, and allergic to hedging. Also `assistant` (neutral),
`coder` (terse, code-first), and `tutor` (patient, builds from what you know). Switch in
the UI, with `/persona <name>` in Telegram or the terminal, or set `persona` in the
config. Add your own in `vesti/persona.py` — they're just data.

---

## Memory

Vesti keeps durable facts about you in a local SQLite database and recalls them by
semantic similarity, so it remembers across conversations without you managing anything.

If the embedding model isn't installed, memory degrades to keyword search rather than
breaking — and once you pull one, existing memories are embedded in the background.

See what it knows with the **Memory** button in the UI, `/memories` in Telegram, or
`vesti chat` → `/memories`. Delete anything it got wrong.

---

## Reasoning models

Models like DeepSeek-R1 and QwQ emit their chain of thought in `<think>` blocks. Vesti
separates that from the answer and tucks it into a collapsible block, so you get a clean
reply but can still see the working when an answer looks wrong.

---

## Other ways to run it

```bash
vesti serve                    # web app + HTTP API (default)
vesti chat                     # terminal client
vesti ask "what is 12 factorial?"   # one-shot, prints and exits
vesti telegram                 # Telegram bridge
vesti doctor                   # check the setup, report what's missing
vesti models                   # installed models and routing
vesti plugin new <name>        # scaffold a plugin
vesti plugin list              # what's loaded
```

### Using something other than Ollama

Any OpenAI-compatible server works — llama.cpp, LM Studio, vLLM, TGI:

```toml
backend = "openai"
openai_base_url = "http://localhost:8000/v1"
```

---

## Configuration

Everything lives in `vesti.toml`, which is commented. Environment variables override it,
using `__` for nesting:

```bash
VESTI_MODELS__CHAT=llama3.3:70b VESTI_SERVER__PORT=9000 vesti serve
```

---

## Development

```bash
./.venv/bin/pip install -e ".[dev]"
./.venv/bin/pytest              # 160 tests, no model server required
```

The test suite mocks the model server, so it runs offline and fast. Layout:

| File | Responsibility |
| --- | --- |
| `agent.py` | The turn loop: stream, call tools, feed results back |
| `llm.py` | Backends — Ollama and OpenAI-compatible |
| `router.py` | Which model handles which task |
| `protocol.py` | Tool-call and reasoning-tag parsing for models without native tools |
| `memory.py` | SQLite conversations and semantic memory |
| `tools/` | Built-in tools |
| `plugins.py` | Loading your own |
| `server.py` | HTTP API and SSE streaming |
| `telegram.py` | Telegram bridge |
| `web/` | The PWA — no build step, no framework, no CDN |

---

## A note on limits

Vesti will run any code the model writes, read and write files, and shell out to your
system if you let it. The guardrails that exist — workspace confinement, timeouts, shell
off by default — are settings you control, not walls. That's deliberate: it's your
machine.

It's worth knowing what that means. A model that misreads a request can delete the wrong
file, and a web page it fetches can contain text designed to manipulate it. Keep
`allow_shell = false` unless you want it, keep the workspace pointed somewhere you don't
mind losing, and don't expose the port to the internet without an `api_key`.

## License

MIT.
