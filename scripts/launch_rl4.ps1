# Starts (or resumes) unshackled generalist RL run rl4 as a detached background process:
# PPO from rl3_ema300 with matched exploration (T=0.65 learner / 0.55 past), LR decay
# (4e-5 -> 1.5e-5), annealed KL ref to rl3 (beta 0.005 -> 0.0), peer-only value loss,
# bounded active past snapshots/iter, and EMA snapshots in the league.
#   powershell -ExecutionPolicy Bypass -File scripts\launch_rl4.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\launch_rl4.ps1 -Workers 4 -Actors 1 -MicroBatch 256  # 6 GB GPU
#   Get-Content runs\rl4\run.log -Wait          # follow progress
#   New-Item runs\rl4\STOP                      # stop cleanly after the current iteration
param(
  [string]$Init = "runs\rl3\snapshots\ema00300.pt",
  [string]$Ref = "runs\rl3\snapshots\ema00300.pt",
  [string]$Bc2 = "runs\bc2\best.pt",
  [string]$Name = "rl4",
  [string]$Teams = "data/teams/gen9ou_train",
  [string]$EvalTeams = "data/teams/gen9ou_unseen",
  [double]$OursShare = 0.0,
  [string]$Engine = "js",                             # use "native" once engine\node\pokesim_node.node is built
  [double]$Hours = 40,
  [int]$Games = 512,
  [int]$EvalEvery = 25,
  [int]$Workers = 3,
  [int]$Actors = 2,
  [int]$MicroBatch = 512,
  [switch]$NoSupervise
)
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = (Join-Path (Get-Location) "src")
$py = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }
if ($Engine -eq "native" -and -not $env:POKESIM_NATIVE_PATH -and -not (Test-Path "engine\node\pokesim_node.node")) {
  throw "native engine addon missing: build it (node engine/node/build.mjs) or copy pokesim_node.node into engine\node"
}
if (-not (Test-Path $Init)) { throw "init checkpoint not found: $Init" }
if (-not (Test-Path $Ref)) { throw "ref checkpoint not found: $Ref" }
if (-not (Test-Path $Bc2)) { throw "bc2 checkpoint not found: $Bc2" }
if (-not (Test-Path $Teams)) { throw "training teams dir not found: $Teams (run scripts/build_unseen_teams.py)" }
if (-not (Test-Path $EvalTeams)) { throw "eval teams dir not found: $EvalTeams (run scripts/build_unseen_teams.py)" }

New-Item -ItemType Directory -Force "runs\$Name" | Out-Null
if (-not (Test-Path "runs\$Name\init.pt")) { Copy-Item $Init "runs\$Name\init.pt" }
if (-not (Test-Path "runs\$Name\ref.pt")) { Copy-Item $Ref "runs\$Name\ref.pt" }
if (-not (Test-Path "runs\$Name\bc2.pt")) { Copy-Item $Bc2 "runs\$Name\bc2.pt" }

$cmd = @("scripts/train_rl.py",
  "--init", "runs/$Name/init.pt", "--ref", "runs/$Name/ref.pt",
  "--anchor", "rl3=runs/$Name/init.pt", "--anchor", "bc2=runs/$Name/bc2.pt",
  "--out", "runs/$Name", "--iters", "800", "--hours", "$Hours", "--games", "$Games",
  "--teams", $Teams, "--eval-teams", $EvalTeams, "--ours-share", "$OursShare",
  "--variants", "--variant-swap-rate", "0.15", "--variant-max-swaps", "2",
  "--variant-tweak-rate", "0.25", "--variant-keep-base", "0.40",
  "--device", "cuda", "--engine", $Engine,
  "--workers", "$Workers", "--actors", "$Actors", "--per-worker", "24", "--minibatch", "2048", "--micro-batch", "$MicroBatch",
  "--lr", "4e-5", "--lr-end", "1.5e-5", "--temperature", "0.65", "--past-temperature", "0.55", "--ent-coef", "0.005",
  "--beta-start", "0.005", "--beta-end", "0.0", "--beta-iters", "150",
  "--value-warmup", "2", "--value-peer-only",
  "--self-share", "0.50", "--past-share", "0.40", "--anchor-share", "0.08", "--baseline-share", "0.02",
  "--baselines", "heuristic_belief", "--pfsp-anchors", "--league-ema", "0.08", "--max-past", "30",
  "--past-per-iter", "4", "--milestone-every", "100", "--league-use-ema",
  "--ema-decay", "0.985", "--eval-ema", "--snapshot-cache", "6", "--recycle-every", "40",
  "--snapshot-every", "20", "--eval-every", "$EvalEvery", "--eval-games", "200",
  "--eval-vs", "rl3,bc2,heuristic_belief", "--gate", "rl3", "--gate-min", "0.42")

if ($NoSupervise) {
  $p = Start-Process $py -ArgumentList $cmd -WindowStyle Hidden -PassThru `
         -RedirectStandardOutput "runs\$Name\stdout.log" -RedirectStandardError "runs\$Name\stderr.log"
} else {
  $sup = @("-ExecutionPolicy", "Bypass", "-File", "scripts\supervise_rl.ps1", "-Out", "runs\$Name",
           "-TrainCmd", "`"$($cmd -join ' ')`"")
  $p = Start-Process powershell -ArgumentList $sup -WindowStyle Hidden -PassThru
}
"started RL run '$Name', PID $($p.Id); log: runs\$Name\run.log (supervisor: runs\$Name\supervisor.log)"
