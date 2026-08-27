# Set Vesti up on Windows, from nothing, in one command:
#
#     irm https://raw.githubusercontent.com/Discopancakes/Vesti/HEAD/scripts/bootstrap.ps1 | iex
#
# It installs whatever is missing (Python, Ollama), fetches the code into
# %USERPROFILE%\Vesti, builds the virtualenv, pulls models sized to your GPU,
# and checks the result. Run it again any time -- it skips what is already done
# and never touches uncommitted work in the checkout.
#
# It also works from inside a clone: .\scripts\bootstrap.ps1 sets up that copy
# rather than a second one in your home directory.

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"  # Invoke-WebRequest is far faster without the bar

$Repo = "Discopancakes/Vesti"
$Branch = "claude/local-grok-bot-3v8853"

# Run from a clone and it sets that clone up; run via `irm | iex` and $PSScriptRoot
# is empty, so it goes to the standard place.
if ($PSScriptRoot -and (Test-Path (Join-Path $PSScriptRoot "..\pyproject.toml"))) {
    $Dest = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
} else {
    $Dest = Join-Path $HOME "Vesti"
}

function Write-Step($text) { Write-Host "`n==> $text" -ForegroundColor Cyan }
function Write-Ok($text) { Write-Host "    $text" -ForegroundColor Green }
function Write-Info($text) { Write-Host "    $text" -ForegroundColor DarkGray }
function Write-Warn($text) { Write-Host "    $text" -ForegroundColor Yellow }

function Write-Fatal($text) {
    Write-Host ""
    Write-Host $text -ForegroundColor Red
    Write-Host ""
    exit 1
}

function Test-Command($name) {
    return [bool](Get-Command $name -ErrorAction SilentlyContinue)
}

function Sync-EnvPath {
    # winget updates PATH for *new* shells. Without this, the Python it just
    # installed is invisible to the rest of this run.
    $machine = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $user = [Environment]::GetEnvironmentVariable("Path", "User")
    $env:Path = @($machine, $user | Where-Object { $_ }) -join ";"
}

function Install-Prerequisite($id, $label, $provides) {
    if (-not (Test-Command winget)) {
        Write-Fatal @"
$label is not installed, and winget isn't available to install it.

winget ships with Windows 10 1809 and later as "App Installer". Get it from the
Microsoft Store, or install $label by hand, then run this again.
"@
    }
    Write-Info "installing $label"
    # User scope first so there's no admin prompt; not every package offers it,
    # so fall back to the default scope, which asks for elevation if it needs to.
    winget install -e --id $id --scope user --silent `
        --accept-package-agreements --accept-source-agreements
    Sync-EnvPath
    if (-not (Test-Command $provides)) {
        winget install -e --id $id --silent `
            --accept-package-agreements --accept-source-agreements
        Sync-EnvPath
    }
}

# ---- Python -------------------------------------------------------------

Write-Step "Python"

function Get-CandidateArgv($candidate) {
    # Everything after the command name, as an array.
    #
    # The @() belongs on the assignment. Written the obvious way --
    # `$rest = if ($candidate.Count -gt 1) { $candidate[1..1] } else { @() }` --
    # a one-element slice comes back out of the if as a bare string, and
    # splatting a string spreads its *characters*: the launcher gets called as
    # `py - 3 . 1 2` and every versioned candidate silently fails. The leading
    # comma on the return keeps a one-element array from unrolling the same way.
    $rest = @()
    if ($candidate.Count -gt 1) { $rest = @($candidate[1..($candidate.Count - 1)]) }
    return , $rest
}

function Find-Python {
    # Ask each candidate what it actually is rather than parsing --version, and
    # return the real interpreter path so nothing downstream has to guess.
    $probe = "import sys; print(sys.executable if sys.version_info >= (3, 10) else '')"

    $candidates = @()
    if (Test-Command py) {
        foreach ($v in "3.12", "3.13", "3.11", "3.10") { $candidates += , @("py", "-$v") }
    }
    foreach ($name in "python", "python3") {
        if (Test-Command $name) { $candidates += , @($name) }
    }

    foreach ($candidate in $candidates) {
        $exe = $candidate[0]
        $rest = Get-CandidateArgv $candidate
        try {
            # Consume the output fully. Piping a native command into
            # Select-Object -First stops it early and leaves $LASTEXITCODE
            # meaningless, so the test below is "did a real path come back"
            # rather than an exit code -- which is the stronger check anyway.
            $lines = @(& $exe @rest -c $probe 2>$null)
        } catch {
            continue  # the Microsoft Store stub, a broken shim, a missing version
        }
        $found = @($lines | Where-Object { "$_".Trim() }) | Select-Object -Last 1
        if ($found) {
            $found = "$found".Trim()
            if (Test-Path -LiteralPath $found) { return $found }
        }
    }
    return $null
}

$python = Find-Python
if (-not $python) {
    Install-Prerequisite "Python.Python.3.12" "Python 3.12" "py"
    $python = Find-Python
}
if (-not $python) {
    Write-Fatal @"
Python 3.10 or newer still isn't on PATH after installing it.

Close this window, open a new PowerShell, and run the command again -- a fresh
shell will see it. If that doesn't help, install it from python.org and tick
"Add python.exe to PATH".
"@
}
Write-Ok "using $python"

# ---- Code ---------------------------------------------------------------

Write-Step "Vesti"

if (Test-Path (Join-Path $Dest ".git")) {
    Write-Info "updating the checkout in $Dest"
    # Fast-forward only. If there is local work here, it stays.
    git -C $Dest fetch --quiet origin $Branch 2>&1 | Out-Null
    git -C $Dest merge --ff-only --quiet FETCH_HEAD 2>&1 | Out-Null
    if ($LASTEXITCODE -eq 0) { Write-Ok "up to date" }
    else { Write-Warn "left as-is -- this checkout has local work" }
} elseif (Test-Path (Join-Path $Dest "pyproject.toml")) {
    Write-Ok "using the copy already in $Dest"
} elseif ((Test-Path $Dest) -and @(Get-ChildItem -LiteralPath $Dest -Force).Count -gt 0) {
    Write-Fatal "$Dest already exists and isn't a Vesti checkout. Move it aside and run this again."
} elseif (Test-Command git) {
    Write-Info "cloning into $Dest"
    git clone --quiet --branch $Branch "https://github.com/$Repo.git" $Dest
    if ($LASTEXITCODE -ne 0) { Write-Fatal "git clone failed. Check your connection and try again." }
    Write-Ok "cloned"
} else {
    # No git, and it isn't worth installing one just to download a folder.
    Write-Info "downloading into $Dest"
    $tmp = Join-Path ([IO.Path]::GetTempPath()) ("vesti-" + [Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $tmp | Out-Null
    try {
        $zip = Join-Path $tmp "src.zip"
        Invoke-WebRequest -UseBasicParsing -OutFile $zip `
            -Uri "https://codeload.github.com/$Repo/zip/refs/heads/$Branch"
        Expand-Archive -LiteralPath $zip -DestinationPath $tmp -Force
        $root = Get-ChildItem -LiteralPath $tmp -Directory | Select-Object -First 1
        New-Item -ItemType Directory -Path $Dest -Force | Out-Null
        Copy-Item -Path (Join-Path $root.FullName "*") -Destination $Dest -Recurse -Force
    } finally {
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
    Write-Ok "downloaded"
    Write-Info "no git here, so this is a snapshot -- re-run this command to update it"
}

Set-Location $Dest

# ---- Dependencies -------------------------------------------------------

Write-Step "Dependencies"

$venvPython = Join-Path $Dest ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    & $python -m venv (Join-Path $Dest ".venv")
    if ($LASTEXITCODE -ne 0) { Write-Fatal "Couldn't create the virtualenv in $Dest\.venv." }
}

& $venvPython -m pip install --quiet --upgrade pip
& $venvPython -m pip install --quiet -e $Dest
if ($LASTEXITCODE -ne 0) {
    Write-Fatal @"
Installing the Python packages failed. The output above says why.

The usual cause is a network or proxy problem -- try again. To see the full
error, run:
    $venvPython -m pip install -e "$Dest"
"@
}
Write-Ok "installed"

# ---- Ollama -------------------------------------------------------------

Write-Step "Ollama"

if (-not (Test-Command ollama)) { Install-Prerequisite "Ollama.Ollama" "Ollama" "ollama" }
if (-not (Test-Command ollama)) {
    Write-Fatal @"
Ollama still isn't on PATH after installing it.

Close this window, open a new PowerShell, and run the command again. If that
doesn't help, install it from https://ollama.com/download.
"@
}

function Test-OllamaUp {
    try {
        Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 -Uri "http://127.0.0.1:11434/api/tags" | Out-Null
        return $true
    } catch {
        return $false
    }
}

if (-not (Test-OllamaUp)) {
    Write-Info "starting it"
    # The installer registers a background app; if it isn't up yet, start it.
    $app = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama app.exe"
    try {
        if (Test-Path $app) { Start-Process -FilePath $app | Out-Null }
        else { Start-Process -FilePath "ollama" -ArgumentList "serve" -WindowStyle Hidden | Out-Null }
    } catch {
        Write-Warn "couldn't start it automatically"
    }
    foreach ($attempt in 1..30) {
        if (Test-OllamaUp) { break }
        Start-Sleep -Seconds 1
    }
}

if (-not (Test-OllamaUp)) {
    Write-Fatal @"
Ollama is installed but nothing is answering on port 11434.

Open the Ollama app from the Start menu once -- it stays running in the tray --
then run this command again.
"@
}
Write-Ok "running"

# ---- Models -------------------------------------------------------------

Write-Step "Models"

function Get-VramGB {
    try {
        $raw = @(& nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>$null)
        if ($raw.Count -gt 0) {
            # A number of MiB, or nothing we can use. The shape of the reply is
            # the check; an exit code is not needed and would only mislead.
            $first = "$($raw[0])".Trim()
            if ($first -match '^\d+$') { return [math]::Round([int]$first / 1024, 1) }
        }
    } catch {
        # No NVIDIA GPU, or no driver, or nvidia-smi missing. CPU it is.
        return 0
    }
    return 0
}

$vram = Get-VramGB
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
    $tier = "CPU"
    $models = @("qwen2.5:7b-instruct", "llama3.2:3b", "nomic-embed-text")
    $optional = @("qwen2.5-coder:7b")
}

if ($vram -ge 7) { Write-Ok "${vram}GB of VRAM -- using the $tier set" }
elseif ($vram -gt 0) { Write-Warn "only ${vram}GB of VRAM -- 7B models, partly on the CPU" }
else { Write-Warn "no NVIDIA GPU detected -- 7B models on the CPU, which is slow but works" }

function Read-ModelList($listOutput) {
    # First column of `ollama list`, minus its header row.
    $installed = @{}
    foreach ($line in @($listOutput)) {
        $name = ("$line".Trim() -split '\s+')[0]
        if ($name -and $name -ne "NAME") { $installed[$name.ToLower()] = $true }
    }
    return $installed
}

function Test-ModelPresent($installed, $tag) {
    # Match the whole tag. Testing for "qwen2.5" alone would count a
    # qwen2.5-coder you already have as the chat model you don't, and skip
    # the download you actually need.
    $key = $tag.ToLower()
    if ($key -notmatch ':') { $key = "${key}:latest" }
    return $installed.ContainsKey($key)
}

$present = Read-ModelList @(& ollama list 2>$null)

foreach ($model in $models) {
    if (Test-ModelPresent $present $model) {
        Write-Ok "$model already here"
    } else {
        Write-Info "pulling $model -- first time only, and it is a big download"
        & ollama pull $model
        if ($LASTEXITCODE -ne 0) { Write-Warn "couldn't pull $model; carrying on" }
    }
}

# ---- Config -------------------------------------------------------------

Write-Step "Config"

function Write-Utf8NoBom($path, $text) {
    # Set-Content -Encoding UTF8 means "with BOM" in Windows PowerShell 5.1 and
    # "without" in 7. A BOM on the TOML makes the parser fail on line 1 with a
    # message that points nowhere near the cause, so write the bytes ourselves
    # and get the same file from either shell.
    [System.IO.File]::WriteAllText($path, $text, (New-Object System.Text.UTF8Encoding $false))
}

$configPath = Join-Path $Dest "vesti.local.toml"
if (-not (Test-Path $configPath)) {
    $chat = $models[0]
    $config = @"
# Your local overrides. vesti.toml holds the documented defaults; this file
# wins over it and is gitignored, so your tokens stay out of the repo.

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
"@
    Write-Utf8NoBom $configPath $config
    Write-Ok "wrote vesti.local.toml"
} else {
    Write-Ok "vesti.local.toml already exists, leaving it alone"
}

# A double-clickable launcher, and a shortcut to it on the desktop.
$launcher = Join-Path $Dest "start-vesti.cmd"
@"
@echo off
cd /d "%~dp0"
".venv\Scripts\vesti.exe" --config vesti.local.toml serve
"@ | Set-Content -LiteralPath $launcher -Encoding ASCII

try {
    $shell = New-Object -ComObject WScript.Shell
    $link = $shell.CreateShortcut((Join-Path ([Environment]::GetFolderPath("Desktop")) "Vesti.lnk"))
    $link.TargetPath = $launcher
    $link.WorkingDirectory = $Dest
    $link.Description = "Start Vesti"
    $link.Save()
    Write-Ok "put a Vesti shortcut on your desktop"
} catch {
    Write-Info "couldn't make the desktop shortcut; start-vesti.cmd works the same"
}

# ---- Check --------------------------------------------------------------

Write-Step "Checking it over"

$vesti = Join-Path $Dest ".venv\Scripts\vesti.exe"
& $vesti --config vesti.local.toml doctor

# ---- Done ---------------------------------------------------------------

Write-Host ""
Write-Host "Ready." -ForegroundColor Green
Write-Host ""
Write-Host "  Start it     double-click Vesti on your desktop, or run start-vesti.cmd"
Write-Host "  Then open    http://localhost:8080"
Write-Host "  From a chat  .\.venv\Scripts\vesti.exe --config vesti.local.toml chat"
Write-Host ""
Write-Host "Worth pulling too, so routing has better options to pick from:" -ForegroundColor Cyan
foreach ($model in $optional) { Write-Host "  ollama pull $model" }
Write-Host ""
Write-Host "On your phone: set host = `"0.0.0.0`" and an api_key in vesti.local.toml," -ForegroundColor DarkGray
Write-Host "then open http://<this-pc-ip>:8080 in Safari and Add to Home Screen." -ForegroundColor DarkGray
Write-Host ""
Write-Host "The sandbox for model-written code is Linux-only, so run_python and shell" -ForegroundColor Yellow
Write-Host "run as you here. The shell tool is off by default; leave it that way" -ForegroundColor Yellow
Write-Host "unless you want that." -ForegroundColor Yellow
Write-Host ""

if ([Environment]::UserInteractive) {
    $answer = Read-Host "Start it now? [Y/n]"
    if ($answer -notmatch '^\s*n') {
        Start-Process -FilePath $launcher -WorkingDirectory $Dest
        Start-Sleep -Seconds 3
        Start-Process "http://localhost:8080"
    }

    $answer = Read-Host "Start Vesti whenever you log in? [y/N]"
    if ($answer -match '^\s*y') {
        try {
            $shell = New-Object -ComObject WScript.Shell
            $link = $shell.CreateShortcut((Join-Path ([Environment]::GetFolderPath("Startup")) "Vesti.lnk"))
            $link.TargetPath = $launcher
            $link.WorkingDirectory = $Dest
            $link.Save()
            Write-Ok "done -- remove it from shell:startup to undo"
        } catch {
            Write-Warn "couldn't set that up; add a shortcut to shell:startup by hand"
        }
    }
}
