# Vesti

A Grok-style AI assistant that runs entirely on your own hardware. Your models, your
machine, your data. No API keys, no subscription, no telemetry.

- **Web app you can install on your iPhone** — add to home screen, opens fullscreen like
  a native app. No App Store, no developer account, no sideloading.
- **Telegram bot** — talk to it from anywhere. Long polling, so no port forwarding.
- **Terminal client** — `vesti chat` over SSH.
- **Picks the best model per task** — code goes to a coder model, maths to a reasoning
  model, images to a vision model, "hey" to something small and instant.
- **Works while you're away** — hand it a long job, get a notification when it lands.
- **Starts on its own** — recurring schedules, so it can brief you every morning
  without being asked.
- **Plans and checks itself** — decomposes multi-step work, then verifies the answer
  against what you actually asked before returning it.
- **Tools** — web search, Python execution, file read/write, shell, long-term memory,
  and your own documents.
- **Speaks MCP** — connect any Model Context Protocol server and inherit its whole
  toolset without writing code.
- **Remembers you** — durable facts stored locally with semantic recall, and long
  conversations compact instead of losing their beginning.
- **Extensible without limit** — drop a `.py` file in the plugins directory and it has a
  new capability.
- **Sandboxed when it matters** — model-written code runs isolated when bubblewrap or
  firejail is installed.

---

## Quick start

**macOS / Linux**

```bash
git clone <your-repo> vesti && cd vesti
./scripts/setup.sh          # installs deps, pulls models, checks everything
./.venv/bin/vesti serve
```

**Windows, from nothing** — paste into PowerShell. Installs Git, Python and Ollama
via winget, then clones and sets up:

```powershell
winget install -e --id Git.Git --silent --accept-package-agreements --accept-source-agreements; winget install -e --id Python.Python.3.12 --silent --accept-package-agreements --accept-source-agreements; winget install -e --id Ollama.Ollama --silent --accept-package-agreements --accept-source-agreements; $env:Path=[Environment]::GetEnvironmentVariable('Path','Machine')+';'+[Environment]::GetEnvironmentVariable('Path','User'); git clone https://github.com/Discopancakes/Vesti.git $HOME\Vesti; cd $HOME\Vesti; git checkout claude/local-grok-bot-3v8853; Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force; .\scripts\setup.ps1
```

Two load-bearing bits in the middle of that line:

- `$env:Path=...` — winget updates PATH for *new* shells, so without re-reading it the
  Python it just installed is invisible to the rest of the command.
- `git checkout ...` — until this branch is merged, `main` is an empty initial commit.
  Clone without the checkout and you get an empty directory and no setup script.

**Windows** (if you already have the repo)

```powershell
git clone <your-repo> vesti; cd vesti
.\scripts\setup.ps1        # same thing, and picks model sizes from your VRAM
.\.venv\Scripts\vesti.exe --config vesti.local.toml serve
```

If PowerShell refuses to run the script, allow it for that session only:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

Open <http://localhost:8080>.

> **Windows caveat:** the execution sandbox uses bubblewrap, which is Linux-only. On
> Windows `run_python` and `shell` execute directly as your user. The shell tool is off
> by default; if you want isolation too, run Vesti inside WSL2.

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

## Work that outlives a request

Ask for something long — "research the top three vector databases and report back" —
and Vesti queues it instead of making you watch a spinner. It works across as many tool
rounds as it needs and pushes the result back when it's done.

```bash
vesti tasks                 # what's queued, running, finished
vesti tasks --show <id>     # the full result and the steps it took
vesti tasks --cancel <id>
```

Phrases like *"in the background"*, *"report back"*, *"let me know when"* trigger the
hand-off; everything else answers immediately as usual. The queue lives in SQLite, so a
restart resumes rather than forgets.

**Getting told when it lands.** In Telegram it just replies. For the installed app, turn
on web push — an iPhone will notify you with the app closed:

```bash
vesti push keys      # generate a VAPID keypair, paste it into vesti.toml
```

Then open **Tasks → Notify me when tasks finish** in the app.

---

## Recurring work

Schedules make it proactive rather than only reactive:

```bash
vesti every "weekdays at 8am" "summarise anything new in my notes"
vesti every "every 2 hours"   "check the build and tell me if it broke"
vesti every "0 9 * * 1"       "what's on this week?"
vesti every --list
vesti every --pause <id> / --resume <id> / --remove <id>
```

It accepts plain phrasing (`every 30m`, `daily at 8am`, `weekdays at 09:00`,
`mondays at 6pm`) as well as cron, because writing `0 8 * * 1-5` from memory is a small
tax on something you should be able to just ask for.

A scheduled run is an ordinary background task — same tools, same notification, same
place in the task list. In Telegram: `/every weekdays at 8am | summarise my notes`.

Schedules fire while `vesti serve` or `vesti telegram` is running. Times are local: "8am"
means 8am where you are.

---

## Planning and self-checking

A local model will cheerfully declare success on work it only half did. Two things push
back on that:

- **Planning.** A request that looks multi-step gets broken into a checklist first, and
  the model works against it. Simple questions skip this entirely — no added latency.
- **Verification.** Before an answer is final, a second pass checks it against your
  original request. If something was skipped, invented, or claimed without being run,
  the critique goes back in and the model gets another round.

```toml
[agent]
plan = "auto"        # "always" | "never"
verify = true
max_verify_rounds = 1
```

Independent tool calls in one turn run concurrently, so three searches take as long as
the slowest rather than the sum.

**Delegation.** Routing picks one model per turn, but a request like "read this stack
trace, write the fix, then explain it" has three different shapes in it. Enable the
`delegate` tool and the model can hand one subtask to whichever model suits it, getting
back just the result — so a long research detour costs the parent a paragraph rather
than twenty tool calls.

```toml
[tools]
enabled = [..., "delegate"]
```

**Context budget.** Tool output is measured against `num_ctx` before every request. Past
the limit, servers silently drop the *start* of the prompt — the system prompt and your
actual question — and answer confidently having forgotten what was asked. Instead, the
oldest and largest tool results are shortened from the middle first, then the oldest
turns; the system prompt and your most recent question are never sacrificed.

**Retries.** A connection refused while Ollama loads a 40GB model into VRAM is retried
with backoff. A 404 for a model you never pulled is not — that just makes you wait
three times as long for the same error.

---

## Your own documents

Point it at your notes and it can answer from them, using the same embedding model as
memory:

```toml
[rag]
enabled = true
paths = ["~/notes", "~/projects/docs"]
```

```bash
vesti index                      # incremental — only changed files are re-read
vesti index --search "that api key thing"
```

Plain text, markdown and code need nothing extra; PDFs want `pip install "vesti[rag]"`.
Answers cite what they used, so you can check where a claim came from.

---

## Connecting MCP servers

Plugins mean writing Python. MCP means pointing at a server someone already wrote and
inheriting its whole toolset — GitHub, Postgres, filesystem, Slack, home automation:

```toml
[mcp.filesystem]
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "~/notes"]

[mcp.github]
command = "npx"
args = ["-y", "@modelcontextprotocol/server-github"]
env = { GITHUB_PERSONAL_ACCESS_TOKEN = "ghp_..." }
```

```bash
vesti mcp     # what connected, and which tools it brought
```

Tools arrive namespaced (`github_create_issue`) so two servers can both expose a
`search`. A server that fails to start is reported and skipped, never fatal. Both stdio
and HTTP transports are supported.

---

## Talking to it

```toml
[voice]
enabled = true
whisper_model = "base.en"
piper_voice = "en_US-amy-medium"
```

`pip install "vesti[voice]"` gets faster-whisper for transcription and Piper for speech,
both running locally. If either is missing, that half reports unavailable and everything
else carries on.

---

## Telling it when it's wrong

Every answer gets a quiet thumbs up/down. A downvote asks what was wrong, and **the note
is kept as a correction in long-term memory** — worth considerably more than the vote.
The votes also nudge model routing: if the 32B keeps disappointing you on code while the
14B doesn't, routing follows the evidence. Bounded so a couple of votes tilt a close
call without overriding a real capability gap.

---

## Tools

| Tool | What it does |
| --- | --- |
| `web_search` | Search the web (SearXNG locally, or DuckDuckGo) |
| `fetch_url` | Fetch a page and extract readable text |
| `run_python` | Execute Python and return the output |
| `shell` | Run a shell command (off by default) |
| `read_file` / `write_file` / `list_dir` | Files, confined to the workspace |
| `search_documents` | Your own indexed notes, docs and code |
| `remember` / `recall` / `forget` | Long-term memory |
| `current_time` | The current date and time |

Plus anything your plugins and MCP servers add.

File tools are confined to `tools.workspace` (`~/vesti-workspace` by default) and
path traversal is refused. Python and shell run with a wall-clock timeout. The shell
tool stays off until you set `allow_shell = true` — it's your machine, but that should
be a decision rather than a default.

### Sandboxing

`run_python` and `shell` execute whatever the model wrote, as you. When bubblewrap or
firejail is installed, that happens inside an isolated namespace instead: the workspace
stays writable, the rest of your filesystem is hidden, and a fresh PID namespace means a
runaway process can't see or signal anything else.

```bash
sudo apt install bubblewrap
```

```toml
[tools]
sandbox = "auto"          # use one if installed (default) | "require" | "off"
sandbox_network = true    # let sandboxed code reach the internet
sandbox_readable = []     # extra paths it may read
```

`auto` degrades to running directly when nothing usable is installed, and says so in
`vesti doctor` — silently running unsandboxed while implying isolation would be worse
than not offering it. Use `require` to refuse instead.

Installed is not the same as usable. Ubuntu 23.10+, unprivileged containers and
hardened kernels restrict user namespaces, so `bwrap` is present and every invocation
fails. Vesti probes the sandbox once at startup rather than trusting that the binary
exists, and `vesti doctor` tells you which case you're in and how to fix it:

```bash
sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0   # Ubuntu 23.10+
sudo sysctl -w kernel.unprivileged_userns_clone=1               # older kernels
```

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
vesti tasks                    # background work
vesti every "weekdays at 8am" "..."   # recurring work
vesti index                    # index your documents
vesti mcp                      # connected MCP servers and their tools
vesti push keys                # generate web-push keys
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
./.venv/bin/pytest              # 388 tests, no model server required
```

The test suite mocks the model server, so it runs offline and fast. The sandbox tests
exercise real isolation when bubblewrap is present and skip when it isn't. CI runs the
suite on Python 3.10–3.13, plus ruff and a syntax check of the web client. Layout:

| File | Responsibility |
| --- | --- |
| `agent.py` | The turn loop: stream, call tools, feed results back |
| `planner.py` | Decomposing multi-step work and checking the answer |
| `llm.py` | Backends — Ollama and OpenAI-compatible |
| `router.py` | Which model handles which task |
| `protocol.py` | Tool-call and reasoning-tag parsing for models without native tools |
| `memory.py` | SQLite: conversations, memory, documents, tasks, feedback |
| `tasks.py` | The background queue and its worker |
| `schedule.py` | Recurrence parsing and the scheduler |
| `budget.py` | Keeping a prompt inside the context window |
| `sandbox.py` | Isolating model-written code |
| `notify.py` | Web push and delivery of finished work |
| `rag.py` | Indexing and searching your own files |
| `mcp.py` | Model Context Protocol client |
| `voice.py` | Speech in and out |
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
