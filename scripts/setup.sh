#!/usr/bin/env bash
# Get Vesti running from a clean machine.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "==> Python environment"
if [ ! -d .venv ]; then
    python3 -m venv .venv
fi
./.venv/bin/pip install --quiet --upgrade pip
./.venv/bin/pip install --quiet -e .
echo "    ok"

echo "==> Ollama"
if ! command -v ollama >/dev/null 2>&1; then
    cat <<'MSG'
    Ollama is not installed. Install it, then re-run this script:

      macOS / Linux:  curl -fsSL https://ollama.com/install.sh | sh
      Windows:        https://ollama.com/download

MSG
    exit 1
fi

if ! curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
    echo "    starting ollama serve in the background"
    (ollama serve >/dev/null 2>&1 &)
    for _ in $(seq 1 20); do
        curl -sf http://localhost:11434/api/tags >/dev/null 2>&1 && break
        sleep 0.5
    done
fi
echo "    ok"

echo "==> Models"
# Sized for a 16GB machine. Swap these for bigger ones if you have the VRAM.
pull() {
    if ollama list 2>/dev/null | grep -q "^$1"; then
        echo "    $1 already present"
    else
        echo "    pulling $1"
        ollama pull "$1"
    fi
}
pull qwen2.5:14b-instruct     # general chat
pull qwen2.5:3b-instruct      # fast: titles, routing, small talk
pull nomic-embed-text         # long-term memory

echo
echo "Optional, for the router to have better options:"
echo "    ollama pull qwen2.5-coder:14b   # code"
echo "    ollama pull deepseek-r1:14b     # maths and reasoning"
echo "    ollama pull qwen2.5vl:7b        # images"
echo

echo "==> Checking the setup"
./.venv/bin/vesti doctor || true

echo
echo "Ready. Start it with:"
echo "    ./.venv/bin/vesti serve"
