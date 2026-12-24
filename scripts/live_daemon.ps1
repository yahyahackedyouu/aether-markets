# AETHER autonomous live + evolution loop (local scheduled-task fallback).
# Runs every 5 minutes while the user is logged in:
#   1) engine/live_cycle.py  -> forecasts, resolutions, SQLite persistence, dashboard data
#   2) engine/evolve.py --if-due --interval 1800 -> walk-forward RL audit, new hypotheses,
#      champion/challenger promotion decisions, shadow replay refresh every 12h
# It pushes to GitHub when live.json was last committed >= 10 minutes ago so legacy
# GitHub Pages builds stay under their soft hourly build limit. No secrets are stored.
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
$env:PYTHONIOENCODING = "utf-8"
$py = "C:\Python312\python.exe"
if (!(Test-Path $py)) { $py = "python" }
$git = "C:\Program Files\Git\cmd\git.exe"
if (!(Test-Path $git)) { $git = "git" }

Log "cycle start"
& $py "engine\live_cycle.py" *>> $log
$liveRc = $LASTEXITCODE
Log "live_cycle rc=$liveRc"
& $py "engine\evolve.py" --if-due --interval 1800 *>> $log
$evolveRc = $LASTEXITCODE
Log "evolve rc=$evolveRc"

& $git add "docs/data/live.json" "docs/data/market_cache.json" "docs/data/evolution.json" 2>> $log
& $git diff --cached --quiet 2>> $log
if ($LASTEXITCODE -ne 0) {
  $last = 0
  try { $last = [int](& $git log -1 --format=%ct -- "docs/data/live.json" 2>> $log) } catch { $last = 0 }
  $now = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
  if (($now - $last) -ge 600) {
    $stamp = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    & $git commit -m "chore(live): autonomous cycle + research $stamp" *>> $log
    & $git pull --rebase --autostash origin main *>> $log
    & $git -c credential.helper= push origin main *>> $log
    Log "push attempt finished rc=$LASTEXITCODE"
  } else {
    Log "cycle stored; push deferred to respect 10-minute cadence / Pages build limits"
  }
}
Log "cycle end"
