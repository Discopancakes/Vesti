# Checks on scripts/bootstrap.ps1, the Windows installer.
#
#     pwsh -File tests/bootstrap.tests.ps1
#
# It defines the script's functions without running the installer body, then
# exercises the two that have caught real bugs: finding an interpreter, and
# deciding whether a model is already pulled.
#
# Both bugs this guards against were invisible to a reading of the code:
# splatting a bare string spreads its characters, and a substring match on a
# model name silently skips a download you needed. Neither shows up until the
# script runs on a real machine, which is what this is for.

$ErrorActionPreference = "Stop"
$script:failures = 0

function Assert-Equal($name, $got, $want) {
    if ("$got" -eq "$want") {
        Write-Host "  ok   $name -> $got"
    } else {
        Write-Host "  FAIL $name : got '$got', want '$want'" -ForegroundColor Red
        $script:failures++
    }
}

$scriptPath = Join-Path $PSScriptRoot "..\scripts\bootstrap.ps1"
if (-not (Test-Path $scriptPath)) { throw "can't find $scriptPath" }

$parseErrors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile(
    (Resolve-Path $scriptPath).Path, [ref]$null, [ref]$parseErrors)
if ($parseErrors) {
    foreach ($e in $parseErrors) { Write-Host "PARSE line $($e.Extent.StartLineNumber): $($e.Message)" -ForegroundColor Red }
    exit 1
}
Write-Host "`nParse"
Assert-Equal "no syntax errors" $parseErrors.Count 0

# Define the functions only -- running the file would try to install things.
foreach ($f in $ast.FindAll({ $args[0] -is [System.Management.Automation.Language.FunctionDefinitionAst] }, $true)) {
    Invoke-Expression $f.Extent.Text
}

Write-Host "`nFind-Python"
$found = Find-Python
Assert-Equal "finds an interpreter on this machine" ([bool]$found) "True"
if ($found) {
    Assert-Equal "and it really is >= 3.10" `
        (& $found -c "import sys; print(sys.version_info >= (3, 10))") "True"
    Assert-Equal "and the path it returned exists" (Test-Path -LiteralPath $found) "True"
}

Write-Host "`nGet-CandidateArgv"
# The bug this exists to catch: a one-element slice coming back as a bare
# string, which splats as its own characters. `py -3.12` then runs as
# `py - 3 . 1 2`, every versioned candidate fails, and Find-Python quietly
# falls through to whatever bare `python` happens to be first on PATH.
# Asserting on the version alone would not notice -- that fallback is usually
# a perfectly valid 3.10+ too. So assert on what the process actually receives.
if ($found) {
    $echoArgv = "import sys; print('|'.join(sys.argv[1:]))"

    $rest = Get-CandidateArgv @("py", "-3.12")
    Assert-Equal "a version flag arrives as one argument" (& $found -c $echoArgv @rest) "-3.12"

    $rest = Get-CandidateArgv @("python")
    Assert-Equal "a bare command adds no arguments" (& $found -c $echoArgv @rest) ""

    $rest = Get-CandidateArgv @("cmd", "-a", "-b")
    Assert-Equal "several arguments keep their order" (& $found -c $echoArgv @rest) "-a|-b"
}

Write-Host "`nRead-ModelList / Test-ModelPresent"
$listing = @(
    "NAME                     ID              SIZE      MODIFIED",
    "qwen2.5-coder:32b        abc123          19 GB     2 days ago",
    "nomic-embed-text:latest  def456          274 MB    2 days ago"
)
$installed = Read-ModelList $listing

Assert-Equal "header row ignored"         ($installed.ContainsKey("name"))                     "False"
Assert-Equal "counts what is there"       (Test-ModelPresent $installed "qwen2.5-coder:32b")   "True"
Assert-Equal "bare name means :latest"    (Test-ModelPresent $installed "nomic-embed-text")    "True"
Assert-Equal "absent model is absent"     (Test-ModelPresent $installed "llama3.2:3b")         "False"
# The one that matters: qwen2.5-coder must not satisfy a need for qwen2.5.
Assert-Equal "prefix is not a match"      (Test-ModelPresent $installed "qwen2.5:32b-instruct") "False"
Assert-Equal "case does not matter"       (Test-ModelPresent $installed "QWEN2.5-CODER:32B")    "True"

Write-Host "`nGet-VramGB"
# No GPU on a CI runner; the point is that it reports 0 rather than throwing.
$vram = Get-VramGB
Assert-Equal "returns a number" ($vram -is [int] -or $vram -is [double] -or $vram -is [decimal]) "True"
Assert-Equal "and never negative" ($vram -ge 0) "True"

if ($script:failures) {
    Write-Host "`n$($script:failures) failed`n" -ForegroundColor Red
    exit 1
}
Write-Host "`nall passed`n" -ForegroundColor Green
