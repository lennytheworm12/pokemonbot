# Runs (and after a crash resumes) PPO run 2 from net_v2_ppo1. Create runs\net_v2_ppo2\STOP to stop cleanly.
Set-Location (Split-Path (Split-Path $PSScriptRoot)); $env:PYTHONPATH='src'; $env:PYTHONUNBUFFERED='1'; $R='runs\net_v2_ppo2'; New-Item -ItemType Directory -Force $R | Out-Null
$a='scripts/train_rl.py --init runs/net_v2_ppo1/ema.pt --ref runs/net_v2_phase3/best.pt --anchor ppo1=runs/net_v2_ppo1/ema.pt --anchor distill_v2=runs/distill_v2/best.pt --anchor rl3=runs/rl3/best.pt --out runs/net_v2_ppo2 --iters 300 --games 512 --teams data/teams/gen9ou_train --eval-teams data/teams/gen9ou_unseen --ours-share 0 --variants --variant-swap-rate 0.15 --variant-max-swaps 2 --variant-tweak-rate 0.25 --variant-keep-base 0.4 --lr 3e-5 --lr-end 1.5e-5 --epochs 3 --minibatch 2048 --micro-batch 512 --beta-start 0.002 --beta-end 0.0 --beta-iters 100 --value-warmup 0 --temperature 0.5 --past-temperature 0.5 --ema-decay 0.985 --eval-ema --league-use-ema --eval-every 25 --eval-games 200 --eval-vs ppo1,distill_v2,rl3 --gate ppo1 --gate-min 0.42 --baselines heuristic_belief --self-share 0.35 --past-share 0.25 --anchor-share 0.35 --baseline-share 0.05 --pfsp-anchors --past-per-iter 4 --snapshot-every 10 --snapshot-cache 6 --recycle-every 40 --engine native --actors 1 --workers 6 --per-worker 64 --device cuda'
for ($i=0; $i -lt 6; $i++) {
  "[$(Get-Date -f 's')] start #$i" | Add-Content $R\supervisor.log
  $p=Start-Process .venv\Scripts\python.exe -ArgumentList $a -WindowStyle Hidden -PassThru -Wait -RedirectStandardOutput $R\stdout.log -RedirectStandardError $R\stderr.log
  "[$(Get-Date -f 's')] exit $($p.ExitCode)" | Add-Content $R\supervisor.log
  if ($p.ExitCode -eq 0) { break }
  Copy-Item $R\stderr.log "$R\stderr_crash_$i.log"; Start-Sleep 30
}
