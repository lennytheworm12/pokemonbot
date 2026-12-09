# Starts the Foul Play rating run as a standalone background process (it does not need Claude or
# this window to stay open) and returns immediately. Safe to rerun: finished games are skipped.
# Keep the PC awake (Settings > System > Power: Sleep = Never) while it runs.
#   powershell -ExecutionPolicy Bypass -File scripts\rate_foulplay.ps1
#   Get-Content results\ratings_fp.log -Wait     # follow progress
param(
  [string]$Players = "random,maxdmg,heuristic,heuristic_belief,bc1,bc2,foulplay",
  [int]$Games = 200,
  [int]$Clients = 7,
  [string]$FoulPlayDir = "/home/bphan944/foul-play"
)
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force results | Out-Null
$args = @("scripts/rate.py", "play", "--players", $Players, "--games", $Games, "--device", "cuda",
          "--workers", "6", "--foulplay-wsl", "--foulplay-connect-host", "127.0.0.1",
          "--foulplay-dir", $FoulPlayDir, "--foulplay-python", "$FoulPlayDir/.venv/bin/python",
          "--foulplay-clients", $Clients)
$p = Start-Process python -ArgumentList $args -WindowStyle Hidden -PassThru `
       -RedirectStandardOutput results\ratings_fp.log -RedirectStandardError results\ratings_fp.err.log
"started rating run, PID $($p.Id); log: results\ratings_fp.log"
