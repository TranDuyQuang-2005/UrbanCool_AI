[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][int]$OwnerPid,
    [ValidateRange(20,300)][int]$IntervalSeconds=20,
    [double]$CWarningGiB=10.0,
    [double]$CSafePauseGiB=5.0,
    [double]$CEmergencyPauseGiB=3.0,
    [double]$EMinimumGiB=20.0,
    [double]$AbnormalDropMiB=500.0,
    [ValidateRange(180,300)][int]$RollingWindowSeconds=300,
    [ValidateRange(180,300)][int]$SustainedMinimumSeconds=180
)

$ErrorActionPreference='Stop'
$root=[System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
. (Join-Path $PSScriptRoot 'set_urbancool_e_drive_env.ps1') -ProjectRoot $root
. (Join-Path $PSScriptRoot 'phase18_historical_storage_policy.ps1')
$policyPath=Join-Path $root 'configs\phase18_historical_storage_policy.json'
$policy=Get-Content -LiteralPath $policyPath -Raw | ConvertFrom-Json
if($policy.status -ne 'ACTIVE_CANONICAL_POLICY') { throw "Invalid canonical storage policy: $policyPath" }
$IntervalSeconds=[int]$policy.sample_interval_seconds
$CWarningGiB=[double]$policy.c_warning_gib
$CSafePauseGiB=[double]$policy.c_safe_pause_gib
$CEmergencyPauseGiB=[double]$policy.c_emergency_pause_gib
$EMinimumGiB=[double]$policy.e_safe_pause_gib
$AbnormalDropMiB=[double]$policy.abnormal_interval_drop_mib
$RollingWindowSeconds=[int]$policy.rolling_window_seconds
$SustainedMinimumSeconds=[int]$policy.sustained_minimum_seconds
$report=Join-Path $root 'reports\phase18_annual'
$logRoot=Join-Path $report 'historical_full_runtime_logs'
$statePath=Join-Path $report 'historical_full_storage_watchdog.json'
$stopPath=Join-Path $report 'HISTORICAL_FULL_STORAGE_STOP.json'
$logPath=Join-Path $logRoot 'storage_watchdog.jsonl'
New-Item -ItemType Directory -Path $logRoot -Force | Out-Null

$history=@()
$exitCode=0
$exitReason='OWNER_EXITED'
$failure=$null
$started=(Get-Date).ToUniversalTime().ToString('o')
try {
    while ($true) {
        if (-not (Test-Phase18HistoricalWatchdogOwner -OwnerPid $OwnerPid)) { $exitReason='OWNER_EXITED'; break }
        $checked=(Get-Date).ToUniversalTime()
        $c=[System.IO.DriveInfo]::new('C')
        $e=[System.IO.DriveInfo]::new('E')
        $cFree=[int64]$c.AvailableFreeSpace
        $eFree=[int64]$e.AvailableFreeSpace
        $decision=Get-Phase18HistoricalStorageDecision -History $history -CFreeBytes $cFree -EFreeBytes $eFree `
            -CheckedUnixS ([double]([DateTimeOffset]$checked).ToUnixTimeMilliseconds()/1000) `
            -CWarningGiB $CWarningGiB -CSafePauseGiB $CSafePauseGiB -CEmergencyPauseGiB $CEmergencyPauseGiB `
            -EMinimumGiB $EMinimumGiB -AbnormalDropMiB $AbnormalDropMiB `
            -RollingWindowSeconds $RollingWindowSeconds -SustainedMinimumSeconds $SustainedMinimumSeconds `
            -MeaningfulIntervalMiB ([double]$policy.meaningful_interval_mib) `
            -MinimumDeclineIntervals ([int]$policy.minimum_decline_intervals) `
            -MinimumDeclineFraction ([double]$policy.minimum_decline_fraction) `
            -RiskHorizonSeconds ([int]$policy.depletion_risk_horizon_seconds) `
            -DepletionPauseBelowGiB ([double]$policy.c_depletion_projection_pause_below_gib)
        $history=@($decision.history)
        $stopReasons=@($decision.stop_reasons)
        $snapshot=[ordered]@{
            status=$decision.status
            checked_at_utc=$checked.ToString('o'); checked_unix_s=[double]([DateTimeOffset]$checked).ToUnixTimeMilliseconds()/1000
            owner_pid=$OwnerPid; watchdog_pid=$PID; interval_seconds=$IntervalSeconds
            c_free_bytes=$cFree; c_free_gib=[math]::Round($cFree/1GB,6)
            e_free_bytes=$eFree; e_free_gib=[math]::Round($eFree/1GB,6)
            c_interval_drop_bytes=$decision.c_interval_drop_bytes
            c_interval_drop_mib=[math]::Round($decision.c_interval_drop_bytes/1MB,3)
            c_warning=$decision.c_warning
            abnormal_interval_drop_observed=$decision.abnormal_interval_drop_observed
            rolling_window_seconds=$decision.rolling_window_seconds
            rolling_duration_seconds=$decision.rolling_duration_seconds
            rolling_net_drop_bytes=$decision.rolling_net_drop_bytes
            rolling_net_drop_mib=[math]::Round($decision.rolling_net_drop_bytes/1MB,3)
            rolling_decline_intervals=$decision.rolling_decline_intervals
            rolling_meaningful_intervals=$decision.rolling_meaningful_intervals
            rolling_decline_fraction=$decision.rolling_decline_fraction
            rolling_drop_rate_bytes_per_second=$decision.rolling_drop_rate_bytes_per_second
            rolling_drop_rate_mib_per_minute=[math]::Round(($decision.rolling_drop_rate_bytes_per_second*60)/1MB,3)
            projected_seconds_to_5_gib=$decision.projected_seconds_to_5_gib
            sustained_drop=$decision.sustained_drop
            depletion_risk=$decision.depletion_risk
            depletion_projection_blocks_submission=$decision.depletion_projection_blocks_submission
            depletion_projection_warning=$decision.depletion_projection_warning
            c_depletion_projection_pause_below_gib=$decision.c_depletion_projection_pause_below_gib
            project_c_write_detected=$false
            project_c_write_evidence='Controlled UrbanCool runtime paths are on E:; watchdog does not infer process attribution from free-space change alone.'
            stop_reasons=$stopReasons
            canonical_policy_path=$policyPath
            runtime_root=$env:URBANCOOL_RUNTIME_ROOT; automatic_delete_performed=$false
        }
        $json=$snapshot|ConvertTo-Json -Depth 5 -Compress
        $json|Add-Content -LiteralPath $logPath -Encoding UTF8
        Write-Phase18HistoricalAtomicJson -Value $snapshot -LiteralPath $statePath
        if($stopReasons.Count){
            Write-Phase18HistoricalAtomicJson -Value $snapshot -LiteralPath $stopPath
            $exitReason='STORAGE_STOP'
            break
        }
        Start-Sleep -Seconds $IntervalSeconds
    }
} catch {
    $exitCode=1
    $exitReason='WATCHDOG_EXCEPTION'
    $failure=$_.Exception.ToString()
} finally {
    $exitRecord=[ordered]@{
        script='watch_phase18_historical_storage.ps1'; watchdog_pid=$PID; owner_pid=$OwnerPid
        started_at_utc=$started; ended_at_utc=(Get-Date).ToUniversalTime().ToString('o')
        exit_code=$exitCode; exit_reason=$exitReason; failure_detail=$failure
        interval_seconds=$IntervalSeconds; runtime_root=$env:URBANCOOL_RUNTIME_ROOT
    }
    $exitPath=Join-Path $logRoot ("storage_watchdog_"+(Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssfffZ')+'.exit.json')
    $exitRecord|ConvertTo-Json -Depth 5|Set-Content -LiteralPath $exitPath -Encoding UTF8
}
if($exitCode -ne 0){[Console]::Error.WriteLine($failure)}
exit $exitCode
