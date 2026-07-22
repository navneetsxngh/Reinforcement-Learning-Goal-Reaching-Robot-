<#
.SYNOPSIS
Evaluate periodic RSL-RL checkpoints on identical held-out cases and select best.

.DESCRIPTION
Run directly on Isaac Windows PC. Every candidate receives same seed cohort.
Intermediate candidates may score below final 90% acceptance threshold; sweep
records those failures and selects best without changing scenarios.
#>

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$LogDirectory,
    [string]$IsaacLabBat = 'D:\IsaacLab\isaaclab.bat',
    [int]$SeedBase = 81000,
    [int]$NominalEpisodes = 40,
    [int]$MaxCandidates = 0,
    [string]$OutputModel = 'models\isaac_lab\best_model.pt',
    [string]$OutputMetadata = 'reports\best_isaac_checkpoint.json'
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$ResolvedLog = (Resolve-Path -LiteralPath $LogDirectory).Path
if (-not (Test-Path -LiteralPath $IsaacLabBat -PathType Leaf)) {
    throw "Isaac Lab launcher missing: $IsaacLabBat"
}
if ($NominalEpisodes -lt 1) { throw 'NominalEpisodes must be positive' }
if ($MaxCandidates -lt 0) { throw 'MaxCandidates cannot be negative' }

$Candidates = Get-ChildItem -LiteralPath $ResolvedLog -Filter '*.pt' -File |
    Where-Object { $_.Name -eq 'model_final.pt' -or $_.Name -match '^model_\d+\.pt$' } |
    Sort-Object LastWriteTime, Name
if ($MaxCandidates -gt 0 -and $Candidates.Count -gt $MaxCandidates) {
    $Final = $Candidates | Where-Object Name -eq 'model_final.pt'
    $Periodic = $Candidates | Where-Object Name -ne 'model_final.pt' |
        Select-Object -Last ($MaxCandidates - [int]($null -ne $Final))
    $Candidates = @($Periodic) + @($Final)
}
if (-not $Candidates) { throw "No periodic/final checkpoints found: $ResolvedLog" }

$SweepRoot = Join-Path $ProjectRoot 'artifacts\checkpoint_validation'
New-Item -ItemType Directory -Path $SweepRoot -Force | Out-Null
$Summaries = @()
foreach ($Checkpoint in $Candidates) {
    $Name = [IO.Path]::GetFileNameWithoutExtension($Checkpoint.Name)
    $CandidateDir = Join-Path $SweepRoot $Name
    New-Item -ItemType Directory -Path $CandidateDir -Force | Out-Null
    $Detailed = Join-Path $CandidateDir 'detailed_episodes.json'
    & $IsaacLabBat -p (Join-Path $ProjectRoot 'scripts\evaluate_isaac_lab_goal.py') `
        --headless `
        --checkpoint $Checkpoint.FullName `
        --episodes 8 `
        --nominal_episodes $NominalEpisodes `
        --seed_base $SeedBase `
        --max_retries_per_test 0 `
        --min_nominal_success_rate 0.0 `
        --artifacts_dir (Join-Path 'artifacts\checkpoint_validation' $Name) `
        --output $Detailed
    if ($LASTEXITCODE -ne 0) {
        throw "Evaluation runtime failed for checkpoint: $($Checkpoint.FullName)"
    }
    $Summary = Join-Path $CandidateDir 'summary.json'
    if (-not (Test-Path -LiteralPath $Summary -PathType Leaf)) {
        throw "Evaluation summary missing for checkpoint: $($Checkpoint.FullName)"
    }
    $Summaries += $Summary
}

$Python = Join-Path (Split-Path -Parent $IsaacLabBat) '_isaac_sim\python.bat'
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Isaac Python launcher missing: $Python"
}
& $Python (Join-Path $ProjectRoot 'scripts\select_best_isaac_checkpoint.py') `
    @Summaries `
    --output (Join-Path $ProjectRoot $OutputModel) `
    --metadata (Join-Path $ProjectRoot $OutputMetadata)
if ($LASTEXITCODE -ne 0) { throw 'Best-checkpoint selection failed' }

Write-Host "CHECKPOINT_SWEEP_PASS=$OutputMetadata"
