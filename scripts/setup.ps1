# Get Vesti running on Windows.
#
# Run from the repo root in PowerShell:
#     .\scripts\setup.ps1
#
# If Windows blocks it, allow scripts for this session only:
#     Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

function Write-Step($text) { Write-Host "==> $text" -ForegroundColor Cyan }
function Write-Ok($text)   { Write-Host "    $text" -ForegroundColor Green }
function Write-Warn($text) { Write-Host "    $text" -ForegroundColor Yellow }

# ---- Python -------------------------------------------------------------

Write-Step "Python environment"

$python = $null
foreach ($candidate in @("py -3.12", "py -3.11", "python", "python3")) {
    $parts = $candidate.Split(" ")
    $exe = Get-Command $parts[0] -ErrorAction SilentlyContinue
    if ($exe) {
        $version = & $parts[0] @($parts[1..($parts.Length - 1)]) --version 2>&1
        if ($version -match "Python 3\.(1[0-9])") {
            $python = $candidate
            Write-Ok "using $candidate ($version)"
            break
        }
    }
}

if (-not $python) {
    Write-Host @"
Python 3.10 or newer was not found.

Install it from https://www.python.org/downloads/ and tick
"Add python.exe to PATH" in the installer, then run this script again.
"@ -ForegroundColor Red
    exit 1
}

if (-not (Test-Path ".venv")) {
    $parts = $python.Split(" ")
    & $parts[0] @($parts[1..($parts.Length - 1)]) -m venv .venv
}

$venvPython = Join-Path (Resolve-Path ".venv") "Scripts\python.exe"
& $venvPython -m pip install --quiet --upgrade pip
& $venvPython -m pip install --quiet -e .
Write-Ok "dependencies installed"

# ---- Ollama -------------------------------------------------------------

Write-Step "Ollama"

if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Write-Host @"
Ollama is not installed.

Download the Windows installer from https://ollama.com/download
It runs as a background service and starts with Windows, so there is
nothing to launch by hand afterwards.

Then run this script again.
"@ -ForegroundColor Red
    exit 1
}

# The Windows build runs as a service; give it a moment if it is still coming up.
$reachable = $false
foreach ($attempt in 1..10) {
    try {
        Invoke-WebRequest -Uri "http://localhost:11434/api/tags" -UseBasicParsing -TimeoutSec 3 | Out-Null
        $reachable = $true
        break
    } catch {
        Start-Sleep -Seconds 1
    }
}
if (-not $reachable) {
    Write-Warn "Ollama is installed but not responding on port 11434."
    Write-Warn "Open the Ollama app once, then re-run this script."
    exit 1
}
Write-Ok "running"

# ---- Models -------------------------------------------------------------

Write-Step "Models"

# How much VRAM is there? This decides which sizes are sensible.
$vram = 0
try {
    $raw = & nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>$null
    if ($raw) { $vram = [int](($raw -split "`n")[0].Trim()) / 1024 }
} catch { }

if ($vram -ge 22) {
    $tier = "24GB+"
    $models = @("qwen2.5:32b-instruct", "llama3.2:3b", "nomic-embed-text")
    $optional = @("qwen2.5-coder:32b", "deepseek-r1:14b", "qwen2.5vl:7b")
} elseif ($vram -ge 11) {
    $tier = "12-16GB"
    $models = @("qwen2.5:14b-instruct", "llama3.2:3b", "nomic-embed-text")
    $optional = @("qwen2.5-coder:14b", "deepseek-r1:14b", "qwen2.5vl:7b")
} elseif ($vram -ge 7) {
    $tier = "8GB"
    $models = @("qwen2.5:7b-instruct", "llama3.2:3b", "nomic-embed-text")
    $optional = @("qwen2.5-coder:7b", "deepseek-r1:8b", "qwen2.5vl:7b")
} else {
    $tier = if ($vram -gt 0) { "$([math]::Round($vram,1))GB" } else { "no NVIDIA GPU detected" }
    $models = @("qwen2.5:7b-instruct", "llama3.2:3b", "nomic-embed-text")
    $optional = @("qwen2.5-coder:7b")
    Write-Warn "$tier - starting with 7B models. They will run on CPU, just slowly."
}

if ($vram -ge 7) { Write-Ok "detected ~$([math]::Round($vram,0))GB VRAM - using the $tier set" }

$installed = (& ollama list) -join "`n"
foreach ($model in $models) {
    $base = $model.Split(":")[0]
    if ($installed -match [regex]::Escape($base)) {
        Write-Ok "$model already present"
    } else {
        Write-Host "    pulling $model (this takes a while the first time)"
        & ollama pull $model
    }
}

Write-Host ""
Write-Host "Optional, so routing has better options to choose from:" -ForegroundColor Cyan
foreach ($model in $optional) { Write-Host "    ollama pull $model" }
Write-Host ""

# ---- Config -------------------------------------------------------------

Write-Step "Config"

if (-not (Test-Path "vesti.local.toml")) {
    $chat = $models[0]
    @"
# Your local overrides. vesti.toml holds the documented defaults; this file
# wins over it and is gitignored, so your tokens stay out of the repo.
#
# Use it with:  vesti --config vesti.local.toml serve

[models]
chat  = "$chat"
fast  = "llama3.2:3b"
embed = "nomic-embed-text"

[server]
# 127.0.0.1 keeps it on this machine. Change to "0.0.0.0" to reach it from
# your phone, and set an api_key if you do.
host = "127.0.0.1"
port = 8080
api_key = ""
"@ | Set-Content -Path "vesti.local.toml" -Encoding UTF8
    Write-Ok "wrote vesti.local.toml"
} else {
    Write-Ok "vesti.local.toml already exists, leaving it alone"
}

# ---- Check --------------------------------------------------------------

Write-Step "Checking the setup"
& (Join-Path (Resolve-Path ".venv") "Scripts\vesti.exe") --config vesti.local.toml doctor

Write-Host ""
Write-Host "Ready. Start it with:" -ForegroundColor Green
Write-Host "    .\.venv\Scripts\vesti.exe --config vesti.local.toml serve"
Write-Host ""
Write-Host "Then open http://localhost:8080"
Write-Host ""
Write-Host "Note: the execution sandbox (bubblewrap) is Linux-only, so run_python" -ForegroundColor Yellow
Write-Host "and shell execute directly as your user on Windows. The shell tool is" -ForegroundColor Yellow
Write-Host "off by default; leave it that way unless you want that." -ForegroundColor Yellow
