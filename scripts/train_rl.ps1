# Starts RL training as a standalone background process (it does not need Claude or this
# window to stay open) and returns immediately. Rerun the same command to resume after a
# crash or reboot: training continues from runs\<Name>\state.pt.
# Keep the PC awake (Settings > System > Power: Sleep = Never) while it runs.
#   powershell -ExecutionPolicy Bypass -File scripts\train_rl.ps1
#   Get-Content runs\rl1\run.log -Wait                  # follow progress
#   New-Item runs\rl1\STOP                              # stop cleanly after the current iteration
param(
  [string]$Name = "rl1",
  [string]$Init = "runs/bc2/best.pt",
  [int]$Iters = 1000,
  [int]$Games = 256,
  [int]$Workers = 6,
  [string]$Extra = ""
)
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force "runs\$Name" | Out-Null
$cmd = @("scripts/train_rl.py", "--init", $Init, "--anchor", "bc2=runs/bc2/best.pt", "--out", "runs/$Name",
         "--iters", $Iters, "--games", $Games, "--workers", $Workers, "--device", "cuda")
if ($Extra) { $cmd += $Extra.Split(" ") }
$p = Start-Process python -ArgumentList $cmd -WindowStyle Hidden -PassThru `
       -RedirectStandardOutput "runs\$Name\stdout.log" -RedirectStandardError "runs\$Name\stderr.log"
"started RL run '$Name', PID $($p.Id); log: runs\$Name\run.log"
