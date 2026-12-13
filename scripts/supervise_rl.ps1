# Runs an RL training command and restarts it from its last save (runs\<name>\state.pt) when it
# crashes, so a run doesn't sit dead overnight. Each crash's stderr is kept as
# stderr_crash_<n>.log in the run folder; a clean exit (done, --hours reached, STOP file) ends it.
#   powershell -ExecutionPolicy Bypass -File scripts\supervise_rl.ps1 -Out runs\rl2 -MaxRestarts 20 -- <train_rl.py args>
# Usually started detached by a launcher (scripts\launch_rl2.ps1 -Supervise).
param(
  [Parameter(Mandatory = $true)][string]$Out,
  [int]$MaxRestarts = 20,
  [int]$WaitSeconds = 30,
  [Parameter(ValueFromRemainingArguments = $true)][string[]]$TrainArgs
)
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }
$sup = Join-Path $Out "supervisor.log"
function Log($m) { "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m" | Add-Content $sup }
$TrainArgs = @($TrainArgs | Where-Object { $_ -ne "--" })
for ($n = 0; $n -le $MaxRestarts; $n++) {
  if (Test-Path (Join-Path $Out "STOP")) { Log "STOP file present; not starting"; break }
  Log "start #$n"
  $p = Start-Process $py -ArgumentList $TrainArgs -NoNewWindow -Wait -PassThru `
         -RedirectStandardOutput (Join-Path $Out "stdout.log") -RedirectStandardError (Join-Path $Out "stderr.log")
  Log "exit code $($p.ExitCode)"
  if ($p.ExitCode -eq 0) { break }
  $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
  Copy-Item (Join-Path $Out "stderr.log") (Join-Path $Out "stderr_crash_$stamp.log")
  Start-Sleep -Seconds $WaitSeconds
}
Log "supervisor done"
