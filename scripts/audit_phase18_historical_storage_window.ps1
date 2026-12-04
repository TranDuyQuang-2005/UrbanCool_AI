[CmdletBinding()]
param(
    [ValidateRange(2,30)][int]$Samples=10,
    [ValidateRange(1,300)][int]$IntervalSeconds=20
)

$ErrorActionPreference='Stop'
$root=[System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
. (Join-Path $PSScriptRoot 'phase18_historical_storage_policy.ps1')
$policyPath=Join-Path $root 'configs\phase18_historical_storage_policy.json'
$policy=Get-Content -LiteralPath $policyPath -Raw | ConvertFrom-Json
if($policy.status -ne 'ACTIVE_CANONICAL_POLICY'){throw "Invalid canonical storage policy: $policyPath"}
$history=@()
for($index=0;$index -lt $Samples;$index++){
    $checked=(Get-Date).ToUniversalTime()
    $checkedUnix=[double]([DateTimeOffset]$checked).ToUnixTimeMilliseconds()/1000
    $c=[IO.DriveInfo]::new('C')
    $e=[IO.DriveInfo]::new('E')
    $decision=Get-Phase18HistoricalStorageDecision -History $history `
        -CFreeBytes $c.AvailableFreeSpace -EFreeBytes $e.AvailableFreeSpace -CheckedUnixS $checkedUnix `
        -CWarningGiB ([double]$policy.c_warning_gib) -CSafePauseGiB ([double]$policy.c_safe_pause_gib) `
        -CEmergencyPauseGiB ([double]$policy.c_emergency_pause_gib) -EMinimumGiB ([double]$policy.e_safe_pause_gib) `
        -AbnormalDropMiB ([double]$policy.abnormal_interval_drop_mib) `
        -RollingWindowSeconds ([int]$policy.rolling_window_seconds) `
        -SustainedMinimumSeconds ([int]$policy.sustained_minimum_seconds) `
        -MeaningfulIntervalMiB ([double]$policy.meaningful_interval_mib) `
        -MinimumDeclineIntervals ([int]$policy.minimum_decline_intervals) `
        -MinimumDeclineFraction ([double]$policy.minimum_decline_fraction) `
        -RiskHorizonSeconds ([int]$policy.depletion_risk_horizon_seconds) `
        -DepletionPauseBelowGiB ([double]$policy.c_depletion_projection_pause_below_gib)
    $history=@($decision.history)
    [pscustomobject]@{
        sample=$index+1; utc=$checked.ToString('o')
        c_gib=[math]::Round($c.AvailableFreeSpace/1GB,6)
        e_gib=[math]::Round($e.AvailableFreeSpace/1GB,6)
        status=$decision.status
        interval_drop_mib=[math]::Round($decision.c_interval_drop_bytes/1MB,3)
        rolling_net_drop_mib=[math]::Round($decision.rolling_net_drop_bytes/1MB,3)
        rolling_drop_rate_mib_per_minute=[math]::Round(($decision.rolling_drop_rate_bytes_per_second*60)/1MB,3)
        projected_seconds_to_5_gib=$decision.projected_seconds_to_5_gib
        sustained=$decision.sustained_drop
        depletion_risk=$decision.depletion_risk
        stop_reasons=$decision.stop_reasons
    } | ConvertTo-Json -Compress
    if($index -lt $Samples-1){Start-Sleep -Seconds $IntervalSeconds}
}
