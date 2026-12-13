# Starts (or resumes) RL run rl2 as a detached background process: PPO from the best rl1
# checkpoint, KL to bc2, a league with rl1 checkpoints as anchors, native Rust engine.
# See the PR "Next RL run (rl2)" for why each setting changed from rl1.
#   powershell -ExecutionPolicy Bypass -File scripts\launch_rl2.ps1 -Init runs\rl1\snapshots\it00550.pt
#   Get-Content runs\rl2\run.log -Wait          # follow progress
#   New-Item runs\rl2\STOP                      # stop cleanly after the current iteration
# Evals (1600 games incl. EMA took ~17 min) are every 110 iterations (~6 h, as Bi asked), EMA weights saved but not evaluated.
# Rerun the same command after a reboot: it resumes from runs\rl2\state.pt (the saved settings win).
param(
  [Parameter(Mandatory = $true)][string]$Init,       # best rl1 checkpoint (from the snapshot tournament)
  [string]$Extra2 = "",                               # optional second anchor, e.g. an older rl1 snapshot
  [string]$Name = "rl2",
  [string]$Engine = "native",                         # native needs engine\node\pokesim_node.node
  [double]$Hours = 40,
  [int]$Games = 512,
  [int]$EvalEvery = 110,
  [switch]$NoSupervise                                # default: restart from the last save after a crash
)
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }
if ($Engine -eq "native" -and -not $env:POKESIM_NATIVE_PATH -and -not (Test-Path "engine\node\pokesim_node.node")) {
  throw "native engine addon missing: build it (node engine/node/build.mjs) or copy pokesim_node.node into engine\node"
}
if (-not (Test-Path $Init)) { throw "init checkpoint not found: $Init" }
# Keep a private copy of the start checkpoint so the run never depends on rl1's folder.
New-Item -ItemType Directory -Force "runs\$Name" | Out-Null
if (-not (Test-Path "runs\$Name\init.pt")) { Copy-Item $Init "runs\$Name\init.pt" }
$cmd = @("scripts/train_rl.py",
  "--init", "runs/$Name/init.pt", "--ref", "runs/bc2/best.pt",
  "--anchor", "rl1=runs/$Name/init.pt", "--anchor", "bc2=runs/bc2/best.pt",
  "--out", "runs/$Name", "--iters", "2000", "--hours", "$Hours", "--games", "$Games",
  "--device", "cuda", "--variants", "--engine", $Engine,
  "--workers", "3", "--actors", "2", "--per-worker", "24", "--minibatch", "1024", "--micro-batch", "512",
  "--lr", "3e-5", "--beta-start", "0.005", "--beta-end", "0.005", "--value-warmup", "0",
  "--self-share", "0.40", "--past-share", "0.35", "--anchor-share", "0.20", "--baseline-share", "0.05",
  "--baselines", "heuristic_belief", "--pfsp-anchors", "--league-ema", "0.03",
  "--ema-decay", "0.98", "--no-eval-ema", "--snapshot-cache", "4", "--recycle-every", "100",
  "--snapshot-every", "10", "--eval-every", "$EvalEvery", "--eval-games", "400",
  "--eval-vs", "rl1,bc2", "--gate", "rl1", "--gate-min", "0.42")
if ($Extra2) {
  if (-not (Test-Path "runs\$Name\anchor2.pt")) { Copy-Item $Extra2 "runs\$Name\anchor2.pt" }
  $cmd += @("--anchor", "rl1b=runs/$Name/anchor2.pt")
}
if ($NoSupervise) {
  $p = Start-Process $py -ArgumentList $cmd -WindowStyle Hidden -PassThru `
         -RedirectStandardOutput "runs\$Name\stdout.log" -RedirectStandardError "runs\$Name\stderr.log"
} else {
  # Supervisor: reruns the same command (= resume from state.pt) after a crash, keeping each crash's stderr.
  # Arguments contain no spaces, so they travel as one quoted string and are split again there.
  $sup = @("-ExecutionPolicy", "Bypass", "-File", "scripts\supervise_rl.ps1", "-Out", "runs\$Name",
           "-TrainCmd", "`"$($cmd -join ' ')`"")
  $p = Start-Process powershell -ArgumentList $sup -WindowStyle Hidden -PassThru
}
"started RL run '$Name', PID $($p.Id); log: runs\$Name\run.log (supervisor: runs\$Name\supervisor.log)"
