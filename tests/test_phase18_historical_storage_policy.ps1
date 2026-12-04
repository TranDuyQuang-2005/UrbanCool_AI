$ErrorActionPreference='Stop'
$root=[System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
. (Join-Path $root 'scripts\phase18_historical_storage_policy.ps1')
$policyPath=Join-Path $root 'configs\phase18_historical_storage_policy.json'
$policy=Get-Content -LiteralPath $policyPath -Raw | ConvertFrom-Json

function Assert-True([bool]$Condition,[string]$Message){if(-not $Condition){throw $Message}}
$GiB=[int64]1GB
$MiB=[int64]1MB

$transient=Get-Phase18HistoricalStorageDecision `
    -History @([pscustomobject]@{checked_unix_s=0;c_free_bytes=31*$GiB}) `
    -CFreeBytes (31*$GiB-600*$MiB) -EFreeBytes (170*$GiB) -CheckedUnixS 20
Assert-True ($transient.status -eq 'WARNING') 'A single >500 MiB drop must be a warning.'
Assert-True ($transient.stop_reasons.Count -eq 0) 'A single transient drop must not stop submission.'
Assert-True $transient.abnormal_interval_drop_observed 'Transient-drop evidence was not recorded.'

$recoveryHistory=@(
    [pscustomobject]@{checked_unix_s=0;c_free_bytes=31*$GiB},
    [pscustomobject]@{checked_unix_s=60;c_free_bytes=30*$GiB},
    [pscustomobject]@{checked_unix_s=120;c_free_bytes=29*$GiB}
)
$recovery=Get-Phase18HistoricalStorageDecision -History $recoveryHistory `
    -CFreeBytes (31*$GiB) -EFreeBytes (170*$GiB) -CheckedUnixS 180
Assert-True (-not $recovery.sustained_drop) 'Recovered disk space was incorrectly classified as sustained depletion.'
Assert-True ($recovery.stop_reasons.Count -eq 0) 'Recovered disk space incorrectly stopped submission.'

$sustainedHistory=@(
    [pscustomobject]@{checked_unix_s=0;c_free_bytes=31*$GiB},
    [pscustomobject]@{checked_unix_s=60;c_free_bytes=[int64](30.7*$GiB)},
    [pscustomobject]@{checked_unix_s=120;c_free_bytes=[int64](30.4*$GiB)}
)
$sustained=Get-Phase18HistoricalStorageDecision -History $sustainedHistory `
    -CFreeBytes ([int64](30.1*$GiB)) -EFreeBytes (170*$GiB) -CheckedUnixS 180
Assert-True $sustained.sustained_drop 'Three-minute declining trend was not classified as sustained.'
Assert-True (-not $sustained.depletion_risk) 'High-free-space decline was incorrectly classified as imminent depletion.'
Assert-True ($sustained.stop_reasons.Count -eq 0) 'High-free-space sustained decline incorrectly stopped submission.'

$fluctuationHistory=@(
    [pscustomobject]@{checked_unix_s=0;c_free_bytes=31*$GiB},
    [pscustomobject]@{checked_unix_s=60;c_free_bytes=25*$GiB},
    [pscustomobject]@{checked_unix_s=120;c_free_bytes=30*$GiB}
)
$fluctuation=Get-Phase18HistoricalStorageDecision -History $fluctuationHistory `
    -CFreeBytes ([int64](30.5*$GiB)) -EFreeBytes (170*$GiB) -CheckedUnixS 180
Assert-True (-not $fluctuation.sustained_drop) 'High-free-space fluctuation was incorrectly classified as sustained depletion.'
Assert-True ($fluctuation.stop_reasons.Count -eq 0) 'High-free-space fluctuation incorrectly stopped submission.'

$nearThresholdHistory=@(
    [pscustomobject]@{checked_unix_s=0;c_free_bytes=7*$GiB},
    [pscustomobject]@{checked_unix_s=60;c_free_bytes=[int64](6.5*$GiB)},
    [pscustomobject]@{checked_unix_s=120;c_free_bytes=6*$GiB}
)
$nearThreshold=Get-Phase18HistoricalStorageDecision -History $nearThresholdHistory `
    -CFreeBytes ([int64](5.5*$GiB)) -EFreeBytes (170*$GiB) -CheckedUnixS 180
Assert-True $nearThreshold.sustained_drop 'Near-threshold rapid decline was not classified as sustained.'
Assert-True $nearThreshold.depletion_risk 'Near-threshold rapid decline did not trigger depletion risk.'
Assert-True ($nearThreshold.stop_reasons -contains 'C_DEPLETION_PROJECTED_TO_SAFE_THRESHOLD') 'Projected threshold breach did not stop submission.'

$safe=Get-Phase18HistoricalStorageDecision -History @() -CFreeBytes (4*$GiB) -EFreeBytes (170*$GiB) -CheckedUnixS 0
Assert-True ($safe.stop_reasons -contains 'C_FREE_BELOW_5_GIB_SAFE_PAUSE') 'C below 5 GiB did not safely pause.'
$emergency=Get-Phase18HistoricalStorageDecision -History @() -CFreeBytes (2*$GiB) -EFreeBytes (170*$GiB) -CheckedUnixS 0
Assert-True ($emergency.stop_reasons -contains 'C_FREE_BELOW_3_GIB_EMERGENCY_PAUSE') 'C below 3 GiB did not trigger emergency pause.'
$elow=Get-Phase18HistoricalStorageDecision -History @() -CFreeBytes (30*$GiB) -EFreeBytes (19*$GiB) -CheckedUnixS 0
Assert-True ($elow.stop_reasons -contains 'E_FREE_BELOW_20_GIB_SAFE_PAUSE') 'E below 20 GiB did not safely pause.'

Assert-True (Test-Phase18HistoricalWatchdogOwner -OwnerPid $PID) 'Current PID ownership check failed.'
Assert-True (-not (Test-Phase18HistoricalWatchdogOwner -OwnerPid 2147483647)) 'Missing PID was incorrectly treated as alive.'
Assert-True ($policy.status -eq 'ACTIVE_CANONICAL_POLICY') 'Canonical policy is not active.'
Assert-True ([int]$policy.depletion_risk_horizon_seconds -eq 3600) 'Canonical depletion horizon changed unexpectedly.'

$atomicPath=Join-Path $root '.runtime\phase18_historical_full\tests\watchdog_atomic.json'
Write-Phase18HistoricalAtomicJson -Value ([ordered]@{sequence=1;status='PASS'}) -LiteralPath $atomicPath
Write-Phase18HistoricalAtomicJson -Value ([ordered]@{sequence=2;status='PASS'}) -LiteralPath $atomicPath
$atomicValue=Get-Content -LiteralPath $atomicPath -Raw | ConvertFrom-Json
Assert-True ([int]$atomicValue.sequence -eq 2) 'Atomic watchdog snapshot did not replace an existing destination.'
Assert-True ([string]$atomicValue.status -eq 'PASS') 'Atomic watchdog snapshot is not valid JSON evidence.'
$watchdogSource=Get-Content -LiteralPath (Join-Path $root 'scripts\watch_phase18_historical_storage.ps1') -Raw
Assert-True ($watchdogSource -match 'Write-Phase18HistoricalAtomicJson') 'Watchdog is not using the canonical atomic JSON writer.'

foreach($free in @([int64](20*$GiB),[int64](15*$GiB),[int64](15*$GiB-1))){
    $decision=Get-Phase18HistoricalStorageDecision -History @(
        [pscustomobject]@{checked_unix_s=0;c_free_bytes=$free+3*$GiB},
        [pscustomobject]@{checked_unix_s=60;c_free_bytes=$free+2*$GiB},
        [pscustomobject]@{checked_unix_s=120;c_free_bytes=$free+$GiB}
    ) -CFreeBytes $free -EFreeBytes (170*$GiB) -CheckedUnixS 180 -DepletionPauseBelowGiB $policy.c_depletion_projection_pause_below_gib
    Assert-True $decision.depletion_risk 'Boundary test must retain the original mathematical depletion risk.'
    if($free -ge 15*$GiB){
        Assert-True ($decision.status -eq 'WARNING' -and $decision.stop_reasons.Count -eq 0) 'At/above 15 GiB projected depletion must warn without stopping.'
    }else{
        Assert-True ($decision.stop_reasons -contains 'C_DEPLETION_PROJECTED_TO_SAFE_THRESHOLD') 'Below 15 GiB projected depletion must stop.'
    }
}
[pscustomobject]@{status='PASS';tests=22;policy='CANONICAL_RISK_AWARE_ROLLING_WINDOW_15_GIB_DISPATCH'}|ConvertTo-Json -Compress
