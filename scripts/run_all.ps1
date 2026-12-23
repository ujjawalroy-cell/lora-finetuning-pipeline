# Runs the whole pipeline end to end on Windows (PowerShell 5.1+).
#   .\scripts\run_all.ps1                # everything
#   .\scripts\run_all.ps1 -SkipSweep     # reuse finished training runs
# Needs: the venv from the README, Ollama running with llama3.1:8b and the judge model pulled.
param([switch]$SkipSweep, [switch]$SkipJudge, [switch]$SkipForgetting)
$ErrorActionPreference = "Stop"
$env:MLFLOW_DISABLE_AGENT_HINT = "1"
$py = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
Set-Location (Join-Path $PSScriptRoot "..")

function Step($name, [string[]]$cliArgs) {
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    & $py -m lora_pipeline @cliArgs
    if ($LASTEXITCODE -ne 0) { throw "$name failed (exit $LASTEXITCODE)" }
}

Step "Phase 1: dataset" @("data", "--config", "configs/data.yaml")
if (-not $SkipSweep) { Step "Phase 2: sweep" @("sweep", "--config", "configs/sweep.yaml") }
# GPU work below runs one stage at a time: training, evaluation and Ollama must not share VRAM.
Step "Phase 3: evaluation" @("eval", "--config", "configs/eval.yaml")
if (-not $SkipForgetting) { Step "Phase 3: forgetting" @("forgetting", "--config", "configs/eval.yaml") }
if (-not $SkipJudge) { Step "Phase 3: judge" @("judge", "--config", "configs/eval.yaml") }
Step "Phase 4: export + ollama create" @("export", "--config", "configs/deploy.yaml")
Step "Phase 4: benchmark" @("bench", "--config", "configs/deploy.yaml")
Step "Phase 5: report" @("report")
Write-Host "`nDone. Start the demo with: .venv\Scripts\lora-pipeline serve" -ForegroundColor Green
