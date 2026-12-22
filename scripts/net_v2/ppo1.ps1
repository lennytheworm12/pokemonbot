# Runs (and after a crash resumes) the net-v2 PPO run. Create runs\net_v2_ppo1\STOP to stop cleanly.
Set-Location (Split-Path (Split-Path $PSScriptRoot)); $env:PYTHONPATH='src'; $env:PYTHONUNBUFFERED='1'; $R='runs\net_v2_ppo1'; New-Item -ItemType Directory -Force $R | Out-Null
$a='scripts/train_rl.py --init runs/net_v2_phase3/best.pt --anchor net_v2=runs/net_v2_phase3/best.pt --anchor distill_v2=runs/distill_v2/best.pt --anchor rl3=runs/rl3/best.pt --out runs/net_v2_ppo1 --iters 300 --micro-batch 512 --engine native --workers 6 --per-worker 64 --device cuda'
for ($i=0; $i -lt 6; $i++) {
  "[$(Get-Date -f 's')] start #$i" | Add-Content $R\supervisor.log
  $p=Start-Process .venv\Scripts\python.exe -ArgumentList $a -WindowStyle Hidden -PassThru -Wait -RedirectStandardOutput $R\stdout.log -RedirectStandardError $R\stderr.log
  "[$(Get-Date -f 's')] exit $($p.ExitCode)" | Add-Content $R\supervisor.log
  if ($p.ExitCode -eq 0) { break }
  Copy-Item $R\stderr.log "$R\stderr_crash_$i.log"; Start-Sleep 30
}
