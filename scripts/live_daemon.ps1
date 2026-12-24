# AETHER autonomous live cycle (local scheduled-task fallback).
# Runs every 5 minutes while the user is logged in. It refreshes docs/data/live.json
# locally on every run and pushes to GitHub every ~10 minutes so GitHub Pages legacy
# builds stay under their soft hourly build limit. No secrets are stored in this file.
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$logDir = Join-Path $repo "data"
if (!(Test-Path $logDir)) { New-Item -ItemType Directory -Force -Path $logDir | Out-Null }
$log = Join-Path $logDir "live_daemon.log"
if ((Test-Path $log) -and ((Get-Item $log).Length -gt 2097152)) {
  Move-Item -Force $log "$log.old"
}
function Log([string]$msg) {
  Add-Content -Path $log -Value ("[{0}] {1}" -f (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ"), $msg) -Encoding UTF8
}
$env:GIT_TERMINAL_PROMPT = "0"
$env:GIT_ASKPASS = Join-Path $PSScriptRoot "askpass.cmd"
$py = "C:\Python312\python.exe"
if (!(Test-Path $py)) { $py = "python" }
$git = "C:\Program Files\Git\cmd\git.exe"
if (!(Test-Path $git)) { $git = "git" }

Log "cycle start"
& $py "engine\live_cycle.py" *>> $log
if ($LASTEXITCODE -ne 0) {
  Log "live_cycle failed rc=$LASTEXITCODE"
  exit 1
}
& $git add "docs/data/live.json" "docs/data/market_cache.json" 2>> $log
& $git diff --cached --quiet 2>> $log
if ($LASTEXITCODE -ne 0) {
  $last = 0
  try { $last = [int](& $git log -1 --format=%ct -- "docs/data/live.json" 2>> $log) } catch { $last = 0 }
  $now = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
  if (($now - $last) -ge 600) {
    $stamp = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    & $git commit -m "chore(live): autonomous cycle $stamp" *>> $log
    & $git pull --rebase --autostash origin main *>> $log
    & $git -c credential.helper= push origin main *>> $log
    Log "push attempt finished rc=$LASTEXITCODE"
  } else {
    Log "cycle stored; push deferred to respect 10-minute cadence / Pages build limits"
  }
}
Log "cycle end"

