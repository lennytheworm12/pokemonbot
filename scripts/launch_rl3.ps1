# Starts (or resumes) generalist RL run rl3 as a detached background process:
# PPO from rl2_ema600 across 400 diverse training teams + swap-outs (--variants),
# gate-evaluated strictly on the 40 held-out unseen teams.
#   powershell -ExecutionPolicy Bypass -File scripts\launch_rl3.ps1
#   Get-Content runs\rl3\run.log -Wait          # follow progress
#   New-Item runs\rl3\STOP                      # stop cleanly after the current iteration
param(
  [string]$Init = "runs\rl2\snapshots\ema00600.pt",
  [string]$Ref = "runs\bc2\best.pt",
  [string]$Name = "rl3",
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
if (-not (Test-Path $Teams)) { throw "training teams dir not found: $Teams (run scripts/build_unseen_teams.py)" }
if (-not (Test-Path $EvalTeams)) { throw "eval teams dir not found: $EvalTeams (run scripts/build_unseen_teams.py)" }

New-Item -ItemType Directory -Force "runs\$Name" | Out-Null
if (-not (Test-Path "runs\$Name\init.pt")) { Copy-Item $Init "runs\$Name\init.pt" }
if (-not (Test-Path "runs\$Name\ref.pt")) { Copy-Item $Ref "runs\$Name\ref.pt" }

$cmd = @("scripts/train_rl.py",
  "--init", "runs/$Name/init.pt", "--ref", "runs/$Name/ref.pt",
  "--anchor", "rl2=runs/$Name/init.pt", "--anchor", "bc2=runs/$Name/ref.pt",
  "--out", "runs/$Name", "--iters", "800", "--hours", "$Hours", "--games", "$Games",
  "--teams", $Teams, "--eval-teams", $EvalTeams, "--ours-share", "$OursShare",
  "--variants", "--variant-swap-rate", "0.30", "--variant-max-swaps", "3",
  "--variant-tweak-rate", "0.35", "--variant-keep-base", "0.25",
  "--device", "cuda", "--engine", $Engine,
  "--workers", "$Workers", "--actors", "$Actors", "--per-worker", "24", "--minibatch", "4096", "--micro-batch", "$MicroBatch",
  "--lr", "3e-5", "--beta-start", "0.005", "--beta-end", "0.005", "--value-warmup", "0",
  "--self-share", "0.40", "--past-share", "0.35", "--anchor-share", "0.20", "--baseline-share", "0.05",
  "--baselines", "heuristic_belief", "--pfsp-anchors", "--league-ema", "0.03",
  "--ema-decay", "0.98", "--eval-ema", "--snapshot-cache", "4", "--recycle-every", "40",
  "--snapshot-every", "10", "--eval-every", "$EvalEvery", "--eval-games", "200",
  "--eval-vs", "rl2,bc2", "--gate", "rl2", "--gate-min", "0.42")

if ($NoSupervise) {
  $p = Start-Process $py -ArgumentList $cmd -WindowStyle Hidden -PassThru `
         -RedirectStandardOutput "runs\$Name\stdout.log" -RedirectStandardError "runs\$Name\stderr.log"
} else {
  $sup = @("-ExecutionPolicy", "Bypass", "-File", "scripts\supervise_rl.ps1", "-Out", "runs\$Name",
           "-TrainCmd", "`"$($cmd -join ' ')`"")
  $p = Start-Process powershell -ArgumentList $sup -WindowStyle Hidden -PassThru
}
"started RL run '$Name', PID $($p.Id); log: runs\$Name\run.log (supervisor: runs\$Name\supervisor.log)"
