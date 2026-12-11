[CmdletBinding()]
param(
    [ValidateRange(5,300)][int]$IntervalSeconds = 20,
    [switch]$Once
)

$ErrorActionPreference = 'Stop'
$root = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
. (Join-Path $PSScriptRoot 'set_urbancool_e_drive_env.ps1') -ProjectRoot $root

$report = Join-Path $root 'reports\phase18_annual'
$storagePolicy=Get-Content -LiteralPath (Join-Path $root 'configs\phase18_historical_storage_policy.json') -Raw | ConvertFrom-Json
$paths = [ordered]@{
    State        = Join-Path $report 'historical_full_execution_state.json'
    Usage        = Join-Path $report 'historical_full_resource_usage.json'
    Manifest     = Join-Path $report 'historical_full_execution_manifest.json'
    Stage2Auth   = Join-Path $report 'historical_full_stage2_authorization.json'
    BoundedAuth  = Join-Path $report 'historical_stage2_noncommercial_bounded_authorization.json'
    RecoveryAuth = Join-Path $report 'historical_stage2_resource_recovery_authorization.json'
    Quota        = Join-Path $report 'historical_stage2_quota_verification_20261130.json'
    Stage3Quota  = Join-Path $report 'historical_stage3_quota_verification_20261201.json'
    Stage3QuotaRefresh = Join-Path $report 'historical_stage3_noncommercial_runtime_quota_refresh.json'
    Preflight    = Join-Path $report 'historical_full_remote_preflight.json'
    Watchdog     = Join-Path $report 'historical_full_storage_watchdog.json'
    RunnerOwner  = Join-Path $report 'historical_full_runtime_logs\runner_mutex_owner.json'
    SupervisorOwner = Join-Path $report 'historical_full_runtime_logs\auto_recovery_supervisor_owner.json'
    SupervisorState = Join-Path $report 'historical_full_runtime_logs\auto_recovery_supervisor_state.json'
}

function Read-JsonSnapshot {
    param([Parameter(Mandatory=$true)][string]$LiteralPath)

    if (-not (Test-Path -LiteralPath $LiteralPath)) { return $null }
    $lastError = $null
    for ($attempt = 1; $attempt -le 5; $attempt++) {
        try {
            # BOM-aware in Windows PowerShell. Retry if the active runner is
            # atomically replacing a snapshot at this instant.
            return (Get-Content -LiteralPath $LiteralPath -Raw | ConvertFrom-Json)
        } catch {
            $lastError = $_
            Start-Sleep -Milliseconds 100
        }
    }
    throw "Cannot read stable JSON snapshot after 5 attempts: $LiteralPath. $lastError"
}

function Get-FileSha256 {
    param([Parameter(Mandatory=$true)][string]$LiteralPath)
    $stream = [System.IO.File]::OpenRead($LiteralPath)
    $algorithm = [System.Security.Cryptography.SHA256]::Create()
    try {
        return ([System.BitConverter]::ToString($algorithm.ComputeHash($stream))).Replace('-', '').ToUpperInvariant()
    } finally {
        $algorithm.Dispose()
        $stream.Dispose()
    }
}

function Resolve-ActiveStage3Authorization {
    param($State)
    $candidates = New-Object System.Collections.Generic.List[object]
    foreach ($file in @(Get-ChildItem -LiteralPath $report -File -Filter 'historical_stage3_tranche*_authorization.json')) {
        if ($file.Name -notmatch '^historical_stage3_tranche([0-9]+)_authorization\.json$') { continue }
        $document = Read-JsonSnapshot -LiteralPath $file.FullName
        if ($null -eq $document -or $null -eq $document.authorized_task_keys) { continue }
        $number = if ($null -ne $document.authorized_tranche) { [int]$document.authorized_tranche } else { [int]$Matches[1] }
        $candidates.Add([pscustomobject]@{
            Document = $document
            Path = $file.FullName
            Sha256 = Get-FileSha256 -LiteralPath $file.FullName
            TrancheNumber = $number
        })
    }
    if ($candidates.Count -eq 0) { return $null }
    $activeHash = [string]$State.active_stage3_authorization_sha256
    if (-not [string]::IsNullOrWhiteSpace($activeHash)) {
        $match = @($candidates | Where-Object { $_.Sha256 -eq $activeHash } | Sort-Object TrancheNumber -Descending | Select-Object -First 1)
        if ($match.Count -eq 1) { return $match[0] }
    }
    $sessionScope = [string]$State.runner_session.scope
    if (-not [string]::IsNullOrWhiteSpace($sessionScope)) {
        $match = @($candidates | Where-Object { [string]$_.Document.scope -eq $sessionScope } | Sort-Object TrancheNumber -Descending | Select-Object -First 1)
        if ($match.Count -eq 1) { return $match[0] }
    }
    return @($candidates | Sort-Object TrancheNumber -Descending | Select-Object -First 1)[0]
}

function Get-ActiveTrancheSnapshot {
    param($Container,[int]$TrancheNumber,[string]$AuthorizationSha256)
    if ($null -eq $Container) { return $null }
    $preferred = "canonical_stage3_tranche$TrancheNumber"
    $property = $Container.PSObject.Properties[$preferred]
    if ($null -ne $property -and $null -ne $property.Value) { return $property.Value }
    foreach ($candidate in @($Container.PSObject.Properties | Where-Object { $_.Name -match '^canonical_stage3_tranche[0-9]+$' })) {
        if ([string]$candidate.Value.authorization_sha256 -eq $AuthorizationSha256) { return $candidate.Value }
    }
    return $null
}

function Format-Number {
    param($Value, [string]$Pattern = 'N3')
    if ($null -eq $Value) { return 'UNKNOWN' }
    try { return ([double]$Value).ToString($Pattern) } catch { return [string]$Value }
}

function Format-PidList {
    param($Items)
    $ids = @($Items | ForEach-Object { [string]$_.ProcessId })
    if ($ids.Count -eq 0) { return 'NONE' }
    return ($ids -join ',')
}

function Get-TaskCount {
    param($Tasks, [string]$Status)
    return @($Tasks | Where-Object { [string]$_.status -eq $Status }).Count
}

function Get-RemoteCount {
    param($Tasks, [string]$RemoteState)
    return @($Tasks | Where-Object { [string]$_.remote_state -eq $RemoteState }).Count
}

function Get-Stage2StartUtc {
    param($Tasks)
    $candidates = New-Object System.Collections.Generic.List[datetime]
    foreach ($task in @($Tasks)) {
        foreach ($attempt in @($task.attempt_history)) {
            foreach ($value in @($attempt.intent_at_utc, $attempt.started_at_utc)) {
                if ($null -ne $value) {
                    try { $candidates.Add(([datetime]::Parse([string]$value)).ToUniversalTime()) } catch { }
                }
            }
            if ($null -ne $attempt.remote_creation_timestamp_ms) {
                try {
                    $candidates.Add([datetimeoffset]::FromUnixTimeMilliseconds([int64]$attempt.remote_creation_timestamp_ms).UtcDateTime)
                } catch { }
            }
        }
    }
    if ($candidates.Count -eq 0) { return $null }
    return ($candidates | Sort-Object | Select-Object -First 1)
}

function Show-Stage3MonitorSnapshot {
    param($State,$Usage,$Manifest,$Stage3Auth,[string]$Stage3AuthorizationSha256,[int]$TrancheNumber,$Quota,$QuotaRefresh,$Preflight,$Watchdog,$RunnerOwner,$SupervisorOwner,$SupervisorState)
    $allTasks = @($State.tasks)
    $s1 = @($allTasks | Where-Object { [int]$_.stage -eq 1 })
    $s2 = @($allTasks | Where-Object { [int]$_.stage -eq 2 })
    $s3 = @($allTasks | Where-Object { [int]$_.stage -eq 3 })
    $authorized = @{}; foreach($key in @($Stage3Auth.authorized_task_keys)){ $authorized[[string]$key]=$true }
    $tranche = @($s3 | Where-Object { $authorized.ContainsKey([string]$_.task_key) })
    $s1Qc=Get-TaskCount $s1 'QC_COMPLETED'; $s2Qc=Get-TaskCount $s2 'QC_COMPLETED'
    $tQc=Get-TaskCount $tranche 'QC_COMPLETED'; $tPending=Get-TaskCount $tranche 'PENDING'
    $tRunning=Get-RemoteCount $tranche 'RUNNING'; $tReady=Get-RemoteCount $tranche 'READY'
    $tSubmitted=Get-TaskCount $tranche 'SUBMITTED'; $tFailed=Get-TaskCount $tranche 'FAILED_BLOCKED'
    $tAttempts=($tranche | Measure-Object -Property attempts -Sum).Sum
    $tIntent=@($tranche|Where-Object{[string]$_.status -in @('SUBMISSION_INTENT','START_REQUESTED','SUBMISSION_AMBIGUOUS','ASSET_RECONCILIATION_REQUIRED')}).Count
    $active=$tRunning+$tReady
    $snapshot=Get-ActiveTrancheSnapshot -Container $Usage -TrancheNumber $TrancheNumber -AuthorizationSha256 $Stage3AuthorizationSha256
    if($null -eq $snapshot){$snapshot=Get-ActiveTrancheSnapshot -Container $Preflight -TrancheNumber $TrancheNumber -AuthorizationSha256 $Stage3AuthorizationSha256}
    if($null -eq $snapshot){throw "No accounting snapshot matches active Stage 3 tranche $TrancheNumber authorization $Stage3AuthorizationSha256"}
    $trancheTarget=[int]$Stage3Auth.authorized_task_count
    $scopeStart=if($null -ne $Stage3Auth.checkpoint_stage3_qc_completed){[int]$Stage3Auth.checkpoint_stage3_qc_completed}else{0}
    $manifestStage3=@($Manifest.tasks|Where-Object{[int]$_.stage -eq 3})
    $expectedScope=@($manifestStage3|Select-Object -Skip $scopeStart -First $trancheTarget|ForEach-Object{[string]$_.task_key})
    $actualScope=@($Stage3Auth.authorized_task_keys|ForEach-Object{[string]$_})
    $scopeOrderExact=($actualScope.Count -eq $expectedScope.Count)
    if($scopeOrderExact){for($i=0;$i -lt $actualScope.Count;$i++){if($actualScope[$i] -ne $expectedScope[$i]){$scopeOrderExact=$false;break}}}
    $allStage3Qc=Get-TaskCount $s3 'QC_COMPLETED'
    $historicalQc=Get-TaskCount $allTasks 'QC_COMPLETED'

    $allProcesses=@(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue)
    $wrappers=@($allProcesses|Where-Object{$_.Name -eq 'powershell.exe' -and $_.CommandLine -match 'start_phase18_historical_full_runner\.ps1'})
    $workers=@($allProcesses|Where-Object{$_.Name -match '^python(w)?\.exe$' -and $_.CommandLine -match 'run_phase18_historical_full\.py'})
    $watchers=@($allProcesses|Where-Object{$_.Name -eq 'powershell.exe' -and $_.CommandLine -match 'watch_phase18_historical_storage\.ps1'})
    $supervisors=@($allProcesses|Where-Object{$_.Name -eq 'powershell.exe' -and $_.CommandLine -match 'supervise_phase18_historical_full\.ps1'})
    if($wrappers.Count -eq 0 -and $null -ne $RunnerOwner.wrapper_pid){$pidValue=[int]$RunnerOwner.wrapper_pid;if(Get-Process -Id $pidValue -ErrorAction SilentlyContinue){$wrappers=@([pscustomobject]@{ProcessId=$pidValue})}}
    if($watchers.Count -eq 0 -and $null -ne $Watchdog.watchdog_pid){$pidValue=[int]$Watchdog.watchdog_pid;if(Get-Process -Id $pidValue -ErrorAction SilentlyContinue){$watchers=@([pscustomobject]@{ProcessId=$pidValue})}}
    if($supervisors.Count -eq 0 -and $null -ne $SupervisorOwner.supervisor_pid){$pidValue=[int]$SupervisorOwner.supervisor_pid;if(Get-Process -Id $pidValue -ErrorAction SilentlyContinue){$supervisors=@([pscustomobject]@{ProcessId=$pidValue})}}
    $watchdogAge=$null;if($null -ne $Watchdog.checked_at_utc){try{$watchdogAge=[math]::Max(0,((Get-Date).ToUniversalTime()-([datetime]::Parse([string]$Watchdog.checked_at_utc)).ToUniversalTime()).TotalSeconds)}catch{}}
    $watchdogFresh=($watchers.Count -gt 0 -and $null -ne $watchdogAge -and $watchdogAge -le 65)
    $supervisorAge=$null;if($null -ne $SupervisorState.checked_at_utc){try{$supervisorAge=[math]::Max(0,((Get-Date).ToUniversalTime()-([datetime]::Parse([string]$SupervisorState.checked_at_utc)).ToUniversalTime()).TotalSeconds)}catch{}}
    $supervisorFresh=($supervisors.Count -gt 0 -and $null -ne $supervisorAge -and $supervisorAge -le 90)
    $runnerLive=($wrappers.Count -gt 0 -and ($workers.Count -gt 0 -or $watchdogFresh))
    if($tQc -ge $trancheTarget){$lifecycle='TRANCHE_COMPLETE_AWAITING_APPROVAL'}elseif($runnerLive){$lifecycle='EXECUTION_RUNNING'}elseif($active -gt 0){$lifecycle='EXECUTION_INTERRUPTED_REMOTE_ACTIVE'}elseif($tIntent -gt 0){$lifecycle='EXECUTION_INTERRUPTED_UNRESOLVED_SUBMISSION'}elseif([int]$tAttempts -eq 0){$lifecycle='PREPARED_NOT_STARTED'}else{$lifecycle='EXECUTION_INTERRUPTED'}

    $runtimeLimitMinutes=$null;$runtimeStartedUtc=$null;$runtimeDeadlineUtc=$null
    $runtimeElapsedMinutes=$null;$runtimeRemainingMinutes=$null;$runtimeTelemetry='UNAVAILABLE'
    if($runnerLive -and $null -ne $RunnerOwner.max_runtime_minutes){
        $runtimeLimitMinutes=[int]$RunnerOwner.max_runtime_minutes
        try{$runtimeStartedUtc=([datetime]::Parse([string]$RunnerOwner.runtime_started_at_utc)).ToUniversalTime()}catch{}
        try{$runtimeDeadlineUtc=([datetime]::Parse([string]$RunnerOwner.runtime_deadline_utc)).ToUniversalTime()}catch{}
        if($null -ne $runtimeStartedUtc){$runtimeElapsedMinutes=[math]::Max(0,((Get-Date).ToUniversalTime()-$runtimeStartedUtc).TotalMinutes)}
        if($null -ne $runtimeDeadlineUtc){$runtimeRemainingMinutes=[math]::Max(0,($runtimeDeadlineUtc-(Get-Date).ToUniversalTime()).TotalMinutes)}
        $runtimeTelemetry='ACTIVE_WRAPPER_OWNER'
    }elseif($null -ne $State.runner_session){
        $runtimeLimitMinutes=$State.runner_session.max_runtime_minutes
        $runtimeStartedUtc=$State.runner_session.started_at_utc
        $runtimeDeadlineUtc=$State.runner_session.deadline_utc
        $runtimeElapsedMinutes=if($null -ne $State.runner_session.elapsed_seconds){[double]$State.runner_session.elapsed_seconds/60.0}else{$null}
        $runtimeRemainingMinutes=if($null -ne $State.runner_session.remaining_seconds){[double]$State.runner_session.remaining_seconds/60.0}else{$null}
        $runtimeTelemetry='STATE_SESSION_SNAPSHOT'
    }elseif($State.status -eq 'PAUSED_RUNTIME_LIMIT'){
        $runtimeTelemetry='LIMIT_REACHED_LEGACY_SESSION_WITHOUT_DURATION_TELEMETRY'
    }

    $startUtc=Get-Stage2StartUtc -Tasks $tranche
    $elapsedHours=$null;$wallThroughput=$null;$activeThroughput=$null;$etaTranche='UNKNOWN';$etaFull='UNKNOWN'
    $remoteRuntimeSeconds=0.0
    foreach($task in $tranche){foreach($attempt in @($task.attempt_history)){if($null -ne $attempt.remote_runtime_s){$remoteRuntimeSeconds += [double]$attempt.remote_runtime_s}}}
    if($null -ne $startUtc -and $tQc -gt 0){
        $elapsedHours=[math]::Max(0.001,((Get-Date).ToUniversalTime()-$startUtc).TotalHours)
        $wallThroughput=[double]$tQc/$elapsedHours
        if($remoteRuntimeSeconds -gt 0){$activeThroughput=[double]$tQc/($remoteRuntimeSeconds/3600.0)}
        if($runnerLive -and $wallThroughput -gt 0){
            $etaTranche=('{0:N2} h'-f (($trancheTarget-$tQc)/$wallThroughput))
            $etaFull=('{0:N2} h'-f ((1896-$allStage3Qc)/$wallThroughput))
        } else {$etaTranche="ETA suppressed ($lifecycle)";$etaFull=$etaTranche}
    }
    $strictPass=($Quota.status -eq 'PASS_QUOTA_VERIFIED' -and $Quota.quota_gate_pass -eq $true)
    $monitoringReadable=($Quota.completed_usage.access.ok -eq $true)
    $monthlyUsage=if($monitoringReadable){$Quota.completed_usage.total_eecu_s}else{$null}
    $monthlyRemaining=if($monitoringReadable){$Quota.community_monthly_remaining_lower_bound_eecu_s}else{$null}
    $bounded=$Quota.noncommercial_bounded_authorization_evidence
    $c=[System.IO.DriveInfo]::new('C');$e=[System.IO.DriveInfo]::new('E')
    Write-Host ("Phase 18 Historical Full canonical Stage 3 monitor - {0}" -f (Get-Date).ToString('yyyy-MM-dd HH:mm:ss zzz'))
    Write-Host ("Raw state={0}; liveness={1}; updated UTC={2}" -f $State.status,$lifecycle,$State.updated_at_utc)
    Write-Host ''
    Write-Host 'EXECUTION'
    Write-Host ("  Current execution stage: STAGE_3_CANONICAL_TRANCHE_{0}" -f $TrancheNumber)
    $effectiveGate=if($tQc -ge $trancheTarget){"TRANCHE${TrancheNumber}_PASS_AWAITING_APPROVAL"}elseif($runnerLive){"AUTHORIZED_TRANCHE${TrancheNumber}_RUNNING"}else{"AUTHORIZED_TRANCHE${TrancheNumber}_PREPARED"}
    Write-Host ("  Effective gates: Stage 1=PASS; Stage 2=PASS; Stage 3={0}; next tranche=LOCKED" -f $effectiveGate)
    Write-Host ("  Raw checkpoint Stage 3 gate (diagnostic): {0}" -f $State.stage_gates.'3')
    Write-Host ("  Stage 1 progress: {0}/36; Stage 2 progress: {1}/72" -f $s1Qc,$s2Qc)
    Write-Host ("  Stage 3 tranche-{0} progress: {1}/{2}; total Stage 3: {3}/1896" -f $TrancheNumber,$tQc,$trancheTarget,$allStage3Qc)
    Write-Host ("  Tranche states: RUNNING={0}; READY={1}; SUBMITTED={2}; PENDING={3}; QC_COMPLETED={4}; FAILED_BLOCKED={5}; unresolved intent={6}" -f $tRunning,$tReady,$tSubmitted,$tPending,$tQc,$tFailed,$tIntent)
    Write-Host ("  Historical Full QC: {0}/2004; including canary: {1}/2016" -f $historicalQc,(12+$historicalQc))
    Write-Host ("  Runtime envelope: limit={0} min; elapsed={1} min; remaining={2} min; telemetry={3}" -f (Format-Number $runtimeLimitMinutes 'N0'),(Format-Number $runtimeElapsedMinutes 'N1'),(Format-Number $runtimeRemainingMinutes 'N1'),$runtimeTelemetry)
    Write-Host ("  Runtime started/deadline UTC: {0} / {1}" -f $runtimeStartedUtc,$runtimeDeadlineUtc)
    Write-Host ''
    Write-Host 'QUOTA / AUTHORIZATION'
    Write-Host ("  Strict quota verification: {0}; PASS={1}; monthly usage={2}; remaining={3}" -f $Quota.status,$strictPass,(Format-Number $monthlyUsage),(Format-Number $monthlyRemaining))
    Write-Host ("  Bounded Community authorization: {0}; gate_pass={1}; registration={2}; monthly quota={3}" -f $bounded.status,$bounded.gate_pass,$Quota.project_config.registrationState,(Format-Number $Quota.effective_monthly_quota_eecu_s 'N0'))
    $refreshAge=$null;if($null -ne $QuotaRefresh.checked_at_utc){try{$refreshAge=[math]::Max(0,((Get-Date).ToUniversalTime()-([datetime]::Parse([string]$QuotaRefresh.checked_at_utc)).ToUniversalTime()).TotalSeconds)}catch{}}
    Write-Host ("  Runtime quota refresh: {0}; age={1}s; Cloud Monitoring queried={2}; quota/restricted failures={3}" -f $QuotaRefresh.status,(Format-Number $refreshAge 'N0'),$QuotaRefresh.cloud_monitoring_query_performed,$QuotaRefresh.quota_or_restricted_mode_failure_count)
    $proactive=$State.stage3_proactive_quota_refresh
    Write-Host ("  Proactive refresh loop: {0}; checked={1}; evidence age={2}s; due in={3}s; live refresh performed={4}" -f $proactive.status,$proactive.checked_at_utc,(Format-Number $proactive.evidence_age_s 'N0'),(Format-Number $proactive.seconds_until_due 'N0'),$proactive.canonical_live_refresh_performed)
    Write-Host ("  Active authorization SHA-256: {0}; exact scope={1} task(s); frozen order={2}; grouped export=FORBIDDEN" -f $Stage3AuthorizationSha256,$Stage3Auth.authorized_task_count,$scopeOrderExact)
    Write-Host ''
    Write-Host 'RESOURCE ACCOUNTING'
    Write-Host ("  Effective internal budget: {0}; active tranche budget: {1}; frozen-manifest legacy budget: {2}" -f (Format-Number $Stage3Auth.effective_internal_total_budget_eecu_s 'N0'),(Format-Number $Stage3Auth.incremental_stage3_tranche_budget_eecu_s 'N0'),(Format-Number $Manifest.additional_budget_eecu_s 'N0'))
    Write-Host ("  Tranche budget: {0}; used={1}; forecast={2}; remaining={3}; reserve={4}; headroom={5}" -f (Format-Number $snapshot.incremental_budget_eecu_s),(Format-Number $snapshot.tranche_eecu_used_s),(Format-Number $snapshot.projected_tranche_eecu_s),(Format-Number $snapshot.incremental_remaining_eecu_s),(Format-Number $snapshot.prospective_active_reserve_eecu_s),(Format-Number $snapshot.headroom_after_reserve_eecu_s))
    Write-Host ("  Planning reserve per active/prospective attempt: {0} EECU-s; hard attempt limit={1}" -f (Format-Number $snapshot.per_attempt_planning_reserve_eecu_s),$snapshot.planning_reserve_is_hard_attempt_limit)
    Write-Host ("  Historical cumulative projection/ceiling: {0}/{1}" -f (Format-Number $snapshot.projected_historical_cumulative_eecu_s),(Format-Number $snapshot.historical_cumulative_ceiling_eecu_s))
    Write-Host ("  Full-run conservative projection (all evidence): {0}/{1}" -f (Format-Number $snapshot.full_run_conservative_projection_all_evidence_eecu_s),(Format-Number $snapshot.effective_internal_total_budget_eecu_s 'N0'))
    Write-Host ''
    Write-Host 'CONCURRENCY / LIVENESS / STORAGE'
    Write-Host ("  Canonical C depletion projection: warning only at C >= {0} GiB; rolling stop below {0} GiB. C warning/safe/emergency={1}/{2}/{3}; E minimum={4} GiB" -f $storagePolicy.c_depletion_projection_pause_below_gib,$storagePolicy.c_warning_gib,$storagePolicy.c_safe_pause_gib,$storagePolicy.c_emergency_pause_gib,$storagePolicy.e_safe_pause_gib)
    Write-Host ("  Remote concurrency: RUNNING={0}; READY={1}; active={2}; ceiling=2" -f $tRunning,$tReady,$active)
    Write-Host ("  Runner wrapper PID(s): {0}; worker PID(s): {1}; watchdog PID(s): {2}" -f (Format-PidList $wrappers),(Format-PidList $workers),(Format-PidList $watchers))
    Write-Host ("  Supervisor PID(s): {0}; status={1}; heartbeat={2}; age={3}s; recovery count={4}; last reason={5}" -f (Format-PidList $supervisors),$SupervisorState.status,$SupervisorState.checked_at_utc,(Format-Number $supervisorAge 'N1'),$SupervisorState.consecutive_recoveries,$SupervisorState.last_recovery_reason)
    Write-Host ("  Supervisor management: {0}" -f $(if($supervisorFresh -and $runnerLive){'ACTIVE_MANAGING_RUNNER'}elseif($supervisorFresh){'ACTIVE_NO_RUNNER'}else{'NOT_ACTIVE_OR_STALE'}))
    $watchdogDisplay=if($null -eq $Watchdog){'MISSING'}elseif($null -ne $watchdogAge -and $watchdogAge -gt 65){"$($Watchdog.status) / STALE"}else{[string]$Watchdog.status}
    Write-Host ("  Watchdog={0}; heartbeat={1}; age={2}s" -f $watchdogDisplay,$Watchdog.checked_at_utc,(Format-Number $watchdogAge 'N1'))
    Write-Host ("  Disk: C={0} GiB; E={1} GiB; runtime={2}" -f (Format-Number ($c.AvailableFreeSpace/1GB)),(Format-Number ($e.AvailableFreeSpace/1GB)),$env:URBANCOOL_RUNTIME_ROOT)
    Write-Host ''
    Write-Host 'THROUGHPUT / ETA'
    Write-Host ("  Wall-clock throughput={0} task/h; active remote throughput={1} task-runtime/h; elapsed={2} h" -f (Format-Number $wallThroughput),(Format-Number $activeThroughput),(Format-Number $elapsedHours))
    $configuredMilestones=@($Stage3Auth.checkpoint_report_milestones|ForEach-Object{[int]$_})
    $writtenMilestones=@($configuredMilestones|Where-Object{Test-Path -LiteralPath (Join-Path $report ("historical_stage3_tranche{0}_checkpoint_{1:D3}.json" -f $TrancheNumber,$_))})
    $configuredText=if($configuredMilestones.Count){$configuredMilestones -join '/'}else{'NONE'}
    $writtenText=if($writtenMilestones.Count){$writtenMilestones -join '/'}else{'NONE'}
    Write-Host ("  ETA tranche={0}; ETA full Stage 3={1}; checkpoint reports configured={2}; written={3}" -f $etaTranche,$etaFull,$configuredText,$writtenText)
}

function Show-MonitorSnapshot {
    $state       = Read-JsonSnapshot -LiteralPath $paths.State
    $usage       = Read-JsonSnapshot -LiteralPath $paths.Usage
    $manifest    = Read-JsonSnapshot -LiteralPath $paths.Manifest
    $stage2Auth  = Read-JsonSnapshot -LiteralPath $paths.Stage2Auth
    $boundedAuth = Read-JsonSnapshot -LiteralPath $paths.BoundedAuth
    $recoveryAuth = Read-JsonSnapshot -LiteralPath $paths.RecoveryAuth
    $quota       = Read-JsonSnapshot -LiteralPath $paths.Quota
    $stage3Quota = Read-JsonSnapshot -LiteralPath $paths.Stage3Quota
    $stage3QuotaRefresh = Read-JsonSnapshot -LiteralPath $paths.Stage3QuotaRefresh
    $preflight    = Read-JsonSnapshot -LiteralPath $paths.Preflight
    $watchdog    = Read-JsonSnapshot -LiteralPath $paths.Watchdog
    $runnerOwner = Read-JsonSnapshot -LiteralPath $paths.RunnerOwner
    $supervisorOwner = Read-JsonSnapshot -LiteralPath $paths.SupervisorOwner
    $supervisorState = Read-JsonSnapshot -LiteralPath $paths.SupervisorState

    if ($null -eq $state) { throw "Execution state missing: $($paths.State)" }
    $activeStage3 = Resolve-ActiveStage3Authorization -State $state
    if ($null -ne $activeStage3) {
        Show-Stage3MonitorSnapshot -State $state -Usage $usage -Manifest $manifest -Stage3Auth $activeStage3.Document -Stage3AuthorizationSha256 $activeStage3.Sha256 -TrancheNumber $activeStage3.TrancheNumber -Quota $stage3Quota -QuotaRefresh $stage3QuotaRefresh -Preflight $preflight -Watchdog $watchdog -RunnerOwner $runnerOwner -SupervisorOwner $supervisorOwner -SupervisorState $supervisorState
        return
    }

    $allTasks = @($state.tasks)
    $stage1Tasks = @($allTasks | Where-Object { [int]$_.stage -eq 1 })
    $stage2Tasks = @($allTasks | Where-Object { [int]$_.stage -eq 2 })
    $s1Qc = Get-TaskCount -Tasks $stage1Tasks -Status 'QC_COMPLETED'
    $s2Qc = Get-TaskCount -Tasks $stage2Tasks -Status 'QC_COMPLETED'
    $s2Running = Get-RemoteCount -Tasks $stage2Tasks -RemoteState 'RUNNING'
    $s2Ready = Get-RemoteCount -Tasks $stage2Tasks -RemoteState 'READY'
    $s2Pending = Get-TaskCount -Tasks $stage2Tasks -Status 'PENDING'
    $s2Submitted = Get-TaskCount -Tasks $stage2Tasks -Status 'SUBMITTED'
    $s2Failed = Get-TaskCount -Tasks $stage2Tasks -Status 'FAILED'
    $s2FailedBlocked = Get-TaskCount -Tasks $stage2Tasks -Status 'FAILED_BLOCKED'
    $s2Ambiguous = Get-TaskCount -Tasks $stage2Tasks -Status 'SUBMISSION_AMBIGUOUS'
    $s2AssetReconciliation = Get-TaskCount -Tasks $stage2Tasks -Status 'ASSET_RECONCILIATION_REQUIRED'
    $s2Intent = @($stage2Tasks | Where-Object { [string]$_.status -in @('SUBMISSION_INTENT','START_REQUESTED') }).Count
    $s2MissingRemoteIdentity = @($stage2Tasks | Where-Object {
        [int]($_.attempts) -gt 0 -and [string]::IsNullOrWhiteSpace([string]$_.task_id) -and
        [string]$_.status -notin @('PENDING','QC_COMPLETED')
    }).Count
    $s2Active = @($stage2Tasks | Where-Object { [string]$_.remote_state -in @('RUNNING','READY') }).Count

    $stage1Target = 36
    $stage2Target = if ($null -ne $stage2Auth.authorized_task_count) { [int]$stage2Auth.authorized_task_count } else { 72 }
    $totalTarget = if ($null -ne $boundedAuth.stop_at_total_qc_completed) { [int]$boundedAuth.stop_at_total_qc_completed } else { $stage1Target + $stage2Target }
    $totalQc = $s1Qc + $s2Qc
    $knownStage2Statuses = @('QC_COMPLETED','PENDING','RUNNING','READY','SUBMITTED','FAILED','FAILED_BLOCKED','SUBMISSION_AMBIGUOUS','ASSET_RECONCILIATION_REQUIRED','SUBMISSION_INTENT','START_REQUESTED','REMOTE_COMPLETED')
    $s2Unknown = @($stage2Tasks | Where-Object { [string]$_.status -notin $knownStage2Statuses }).Count
    $s2Accounted = @($stage2Tasks | Where-Object { -not [string]::IsNullOrWhiteSpace([string]$_.status) }).Count
    $s2MissingStatus = [math]::Max(0, $stage2Target - $s2Accounted)

    if ($s1Qc -lt $stage1Target) {
        $effectiveStage = 'STAGE_1'
    } elseif ($s2Qc -lt $stage2Target) {
        $effectiveStage = 'STAGE_2_EXECUTION'
    } else {
        $effectiveStage = 'STAGE_2_COMPLETE_AWAITING_APPROVAL'
    }

    # Strict verification and bounded authorization are intentionally separate.
    # UNKNOWN monthly usage must never be rendered as strict quota PASS.
    $strictStatus = if ($null -ne $quota.status) { [string]$quota.status } else { 'UNKNOWN' }
    $strictPass = ($quota.quota_gate_pass -eq $true)
    $monitoringReadable = ($null -ne $quota.completed_usage -and $quota.completed_usage.access.ok -eq $true)
    $monthlyUsage = if ($monitoringReadable) { $quota.completed_usage.total_eecu_s } else { $null }
    $monthlyRemaining = if ($monitoringReadable -and $null -ne $quota.effective_monthly_quota_eecu_s) {
        [double]$quota.effective_monthly_quota_eecu_s - [double]$monthlyUsage
    } else { $null }
    $boundedEvidence = $quota.noncommercial_bounded_authorization_evidence
    $boundedStatus = if ($null -ne $boundedAuth.status) { [string]$boundedAuth.status } else { 'MISSING' }
    $boundedGate = ($null -ne $boundedEvidence -and $boundedEvidence.gate_pass -eq $true)

    $conditional = $usage.conditional_stage2
    $effectiveBudget = if ($null -ne $recoveryAuth.effective_internal_total_budget_eecu_s) { $recoveryAuth.effective_internal_total_budget_eecu_s } elseif ($null -ne $boundedAuth.internal_total_budget_eecu_s) { $boundedAuth.internal_total_budget_eecu_s } elseif ($null -ne $stage2Auth.authorized_internal_total_budget_eecu_s) { $stage2Auth.authorized_internal_total_budget_eecu_s } else { $null }
    $originalBudget = if ($null -ne $stage2Auth.frozen_manifest_original_budget_eecu_s) { $stage2Auth.frozen_manifest_original_budget_eecu_s } elseif ($null -ne $manifest.additional_budget_eecu_s) { $manifest.additional_budget_eecu_s } else { $null }
    $incrementalBudget = if ($null -ne $recoveryAuth.effective_incremental_stage2_budget_eecu_s) { $recoveryAuth.effective_incremental_stage2_budget_eecu_s } elseif ($null -ne $conditional.incremental_budget_eecu_s) { $conditional.incremental_budget_eecu_s } else { $boundedAuth.incremental_stage2_budget_eecu_s }
    $cumulativeCeiling = if ($null -ne $recoveryAuth.effective_stage2_cumulative_ceiling_eecu_s) { $recoveryAuth.effective_stage2_cumulative_ceiling_eecu_s } else { $conditional.cumulative_ceiling_eecu_s }
    $runnerBudget = $usage.total_authorized_eecu_s
    $runnerIncrementalBudget = $conditional.incremental_budget_eecu_s
    $runnerCumulativeCeiling = $conditional.cumulative_ceiling_eecu_s
    $budgetPrecedenceMatch = ($null -ne $runnerBudget -and $null -ne $effectiveBudget -and [math]::Abs([double]$runnerBudget - [double]$effectiveBudget) -lt 0.000000001)
    $incrementalPrecedenceMatch = ($null -ne $runnerIncrementalBudget -and $null -ne $incrementalBudget -and [math]::Abs([double]$runnerIncrementalBudget - [double]$incrementalBudget) -lt 0.000000001)
    $ceilingPrecedenceMatch = ($null -ne $runnerCumulativeCeiling -and $null -ne $cumulativeCeiling -and [math]::Abs([double]$runnerCumulativeCeiling - [double]$cumulativeCeiling) -lt 0.000000001)
    $authorizationPrecedenceStatus = if ($budgetPrecedenceMatch -and $incrementalPrecedenceMatch -and $ceilingPrecedenceMatch) { 'MATCH' } else { 'MISMATCH' }

    $startUtc = Get-Stage2StartUtc -Tasks $stage2Tasks
    $throughput = $null
    $eta = 'UNKNOWN'
    $elapsedHours = $null
    if ($null -ne $startUtc -and $s2Qc -gt 0) {
        $elapsedHours = [math]::Max(0.001, ((Get-Date).ToUniversalTime() - $startUtc).TotalHours)
        $throughput = [double]$s2Qc / $elapsedHours
        if ($throughput -gt 0) {
            $etaSpan = [timespan]::FromHours(([double]($stage2Target - $s2Qc) / $throughput))
            $eta = ('{0}d {1}h {2}m' -f [math]::Floor($etaSpan.TotalDays), $etaSpan.Hours, $etaSpan.Minutes)
        }
    }

    $allProcesses = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue)
    $wrappers = @($allProcesses | Where-Object { $_.Name -eq 'powershell.exe' -and $_.CommandLine -match 'start_phase18_historical_full_runner\.ps1' })
    $workers = @($allProcesses | Where-Object { $_.Name -match '^python(w)?\.exe$' -and $_.CommandLine -match 'run_phase18_historical_full\.py' })
    $watchers = @($allProcesses | Where-Object { $_.Name -eq 'powershell.exe' -and $_.CommandLine -match 'watch_phase18_historical_storage\.ps1' })

    # Win32_Process command lines can be unavailable to a non-elevated
    # monitor. Fall back only to PIDs from the mutex owner and signed
    # watchdog heartbeat, and prove each PID still exists with Get-Process.
    # This does not infer ownership from a stale lock file alone.
    if ($wrappers.Count -eq 0 -and $null -ne $runnerOwner.wrapper_pid) {
        $ownerPid = [int]$runnerOwner.wrapper_pid
        if ($null -ne (Get-Process -Id $ownerPid -ErrorAction SilentlyContinue)) {
            $wrappers = @([pscustomobject]@{ ProcessId=$ownerPid; Source='MUTEX_OWNER_PID_VERIFIED' })
        }
    }
    if ($watchers.Count -eq 0 -and $null -ne $watchdog.watchdog_pid) {
        $watchdogPid = [int]$watchdog.watchdog_pid
        if ($null -ne (Get-Process -Id $watchdogPid -ErrorAction SilentlyContinue)) {
            $watchers = @([pscustomobject]@{ ProcessId=$watchdogPid; Source='WATCHDOG_HEARTBEAT_PID_VERIFIED' })
        }
    }

    $stateAge = $null
    if ($null -ne $state.updated_at_utc) {
        try { $stateAge = [math]::Max(0, ((Get-Date).ToUniversalTime() - ([datetime]::Parse([string]$state.updated_at_utc)).ToUniversalTime()).TotalSeconds) } catch { }
    }
    $watchdogAge = $null
    if ($null -ne $watchdog.checked_at_utc) {
        try { $watchdogAge = [math]::Max(0, ((Get-Date).ToUniversalTime() - ([datetime]::Parse([string]$watchdog.checked_at_utc)).ToUniversalTime()).TotalSeconds) } catch { }
    }
    $watchdogLiveAndFresh = (
        $watchers.Count -gt 0 -and $null -ne $watchdogAge -and $watchdogAge -le 65 -and
        $null -ne $watchdog.owner_pid -and $wrappers.Count -gt 0 -and
        [string]$watchdog.owner_pid -eq [string]$wrappers[0].ProcessId
    )
    $runnerLive = ($wrappers.Count -gt 0 -and ($workers.Count -gt 0 -or $watchdogLiveAndFresh))
    if ($s2Qc -ge $stage2Target) {
        $executionLifecycle = 'EXECUTION_COMPLETE'
    } elseif ($runnerLive) {
        $executionLifecycle = 'EXECUTION_RUNNING'
    } elseif ($s2Active -gt 0) {
        $executionLifecycle = 'EXECUTION_INTERRUPTED_REMOTE_ACTIVE'
    } elseif ($s2Intent -gt 0 -or $s2Ambiguous -gt 0 -or $s2AssetReconciliation -gt 0 -or $s2MissingRemoteIdentity -gt 0) {
        $executionLifecycle = 'EXECUTION_INTERRUPTED_UNRESOLVED_SUBMISSION'
    } elseif ($null -ne $stateAge -and $stateAge -gt 65) {
        $executionLifecycle = 'EXECUTION_STALE'
    } else {
        $executionLifecycle = 'EXECUTION_INTERRUPTED'
    }
    $etaDisplay = if ($executionLifecycle -eq 'EXECUTION_RUNNING') { $eta } else { "ETA suppressed ($executionLifecycle)" }

    $watchdogDisplay = if ($null -eq $watchdog) { 'MISSING' } elseif ($null -ne $watchdogAge -and $watchdogAge -gt 65) { "$($watchdog.status) / STALE" } else { [string]$watchdog.status }

    $c = [System.IO.DriveInfo]::new('C')
    $e = [System.IO.DriveInfo]::new('E')
    $nowLocal = Get-Date

    Write-Host ("Phase 18 Historical Full canonical monitor - {0}" -f $nowLocal.ToString('yyyy-MM-dd HH:mm:ss zzz'))
    Write-Host ("Raw checkpoint state (not liveness): {0}; updated UTC={1}" -f $state.status, $state.updated_at_utc)
    Write-Host ''
    Write-Host 'EXECUTION'
    Write-Host ("  Current execution stage: {0}" -f $effectiveStage)
    Write-Host ("  Effective execution state: {0}; snapshot age={1}s" -f $executionLifecycle, (Format-Number $stateAge 'N1'))
    Write-Host ("  Effective gates: Stage 1=PASS; Stage 2={0}; Stage 3=LOCKED" -f $(if ($boundedGate) { 'AUTHORIZED_BOUNDED_NONCOMMERCIAL' } else { 'LOCKED' }))
    Write-Host ("  Raw state gates (diagnostic only): S1={0}; S2={1}; S3={2}" -f $state.stage_gates.'1', $state.stage_gates.'2', $state.stage_gates.'3')
    Write-Host ("  Stage 1 progress: {0}/{1} QC_COMPLETED" -f $s1Qc, $stage1Target)
    Write-Host ("  Stage 2 progress: {0}/{1} QC_COMPLETED" -f $s2Qc, $stage2Target)
    Write-Host ("  Stage 2 states: RUNNING={0}; READY={1}; SUBMITTED={2}; PENDING={3}; QC_COMPLETED={4}; FAILED={5}; FAILED_BLOCKED={6}; AMBIGUOUS={7}; ASSET_RECONCILIATION={8}; INTENT={9}; ID_MISSING={10}; OTHER={11}" -f $s2Running, $s2Ready, $s2Submitted, $s2Pending, $s2Qc, $s2Failed, $s2FailedBlocked, $s2Ambiguous, $s2AssetReconciliation, $s2Intent, $s2MissingRemoteIdentity, $s2Unknown)
    Write-Host ("  Accounted Stage 2 statuses: {0}/{1}; missing task status={2}; remote operations still active={3}; unresolved submission intent={4}" -f $s2Accounted, $stage2Target, $s2MissingStatus, $s2Active, ($s2Intent + $s2Ambiguous + $s2AssetReconciliation + $s2MissingRemoteIdentity))
    Write-Host ("  Total current target: {0}/{1} QC_COMPLETED" -f $totalQc, $totalTarget)
    Write-Host ("  Stage 3: LOCKED (automatic transition={0}; submission authorized={1})" -f $boundedAuth.automatic_stage3_transition, $boundedAuth.stage3_submission_authorized)
    Write-Host ''
    Write-Host 'QUOTA / AUTHORIZATION'
    Write-Host ("  Strict quota verification: {0}; gate_pass={1}" -f $strictStatus, $strictPass)
    Write-Host ("  Registration={0}; monthly quota={1} EECU-s; current-month usage={2}; remaining={3}" -f $quota.project_config.registrationState, (Format-Number $quota.effective_monthly_quota_eecu_s 'N0'), (Format-Number $monthlyUsage 'N3'), (Format-Number $monthlyRemaining 'N3'))
    Write-Host ("  Noncommercial bounded authorization: {0}; evidence={1}; gate_pass={2}" -f $boundedStatus, $boundedEvidence.status, $boundedGate)
    Write-Host ("  Resource recovery overlay: {0}; effective total/incremental={1}/{2} EECU-s" -f $recoveryAuth.status, (Format-Number $recoveryAuth.effective_internal_total_budget_eecu_s 'N0'), (Format-Number $recoveryAuth.effective_incremental_stage2_budget_eecu_s 'N0'))
    Write-Host '  Authorization precedence: RESOURCE_RECOVERY_OVERLAY > NONCOMMERCIAL_BOUNDED > STAGE2_BASE > FROZEN_MANIFEST'
    Write-Host ("  Runner ledger / monitor effective: total={0}/{1}; incremental={2}/{3}; ceiling={4}/{5}; status={6}" -f (Format-Number $runnerBudget 'N0'), (Format-Number $effectiveBudget 'N0'), (Format-Number $runnerIncrementalBudget 'N0'), (Format-Number $incrementalBudget 'N0'), (Format-Number $runnerCumulativeCeiling 'N12'), (Format-Number $cumulativeCeiling 'N12'), $authorizationPrecedenceStatus)
    Write-Host ("  Monitoring limitation: {0}" -f $boundedAuth.monitoring_limitation)
    Write-Host ''
    Write-Host 'RESOURCE ACCOUNTING'
    Write-Host ("  Effective internal budget: {0} EECU-s" -f (Format-Number $effectiveBudget 'N0'))
    Write-Host ("  Original frozen-manifest budget: {0} EECU-s" -f (Format-Number $originalBudget 'N0'))
    Write-Host ("  Total terminal EECU: {0}; full-run conservative projection: {1}" -f (Format-Number $usage.cumulative_terminal_eecu_s 'N6'), (Format-Number $usage.projection.projected_conservative_total_eecu_s 'N3'))
    Write-Host ("  Stage 2 incremental budget: {0}; used={1}; forecast={2}; remaining={3}; headroom(after reserve)={4}" -f (Format-Number $incrementalBudget 'N3'), (Format-Number $conditional.stage2_eecu_used_s 'N6'), (Format-Number $conditional.projected_stage2_eecu_s 'N3'), (Format-Number $conditional.incremental_remaining_eecu_s 'N3'), (Format-Number $conditional.headroom_after_reserve_eecu_s 'N3'))
    Write-Host ("  Stage 2 cumulative projection/ceiling: {0}/{1} EECU-s; active reserve={2}" -f (Format-Number $conditional.projected_cumulative_eecu_s 'N3'), (Format-Number $conditional.cumulative_ceiling_eecu_s 'N3'), (Format-Number $conditional.prospective_active_reserve_eecu_s 'N3'))
    Write-Host ''
    Write-Host 'CONCURRENCY / PROCESSES'
    Write-Host ("  Remote concurrency now: RUNNING={0}; READY={1}; active={2}; observed maximum={3}; scheduler ceiling={4}" -f $s2Running, $s2Ready, $s2Active, $state.stage2_noncommercial_initial_validation.observed_max_running, $boundedAuth.remote_concurrency_ceiling)
    Write-Host ("  Runner wrapper PID(s): {0}" -f (Format-PidList $wrappers))
    Write-Host ("  Worker Python PID(s): {0}" -f (Format-PidList $workers))
    Write-Host ("  Storage watchdog PID(s): {0}; state owner_pid={1}; state watchdog_pid={2}" -f (Format-PidList $watchers), $watchdog.owner_pid, $watchdog.watchdog_pid)
    Write-Host ''
    Write-Host 'STORAGE WATCHDOG'
    Write-Host ("  Status={0}; heartbeat UTC={1}; age={2}s; interval={3}s" -f $watchdogDisplay, $watchdog.checked_at_utc, (Format-Number $watchdogAge 'N1'), $watchdog.interval_seconds)
    Write-Host ("  Disk live: C free={0} GiB; E free={1} GiB; runtime={2}" -f (Format-Number ($c.AvailableFreeSpace/1GB) 'N3'), (Format-Number ($e.AvailableFreeSpace/1GB) 'N3'), $env:URBANCOOL_RUNTIME_ROOT)
    Write-Host ("  Stop reasons: {0}" -f $(if (@($watchdog.stop_reasons).Count) { @($watchdog.stop_reasons) -join ',' } else { 'NONE' }))
    Write-Host ''
    Write-Host 'THROUGHPUT / ETA'
    Write-Host ("  Stage 2 start UTC={0}; elapsed={1} h; completed basis={2} task(s)" -f $(if ($null -ne $startUtc) { $startUtc.ToString('o') } else { 'UNKNOWN' }), (Format-Number $elapsedHours 'N2'), $s2Qc)
    Write-Host ("  Actual Stage 2 throughput={0} QC task/h; ETA to {1}/{1}={2}" -f (Format-Number $throughput 'N3'), $stage2Target, $etaDisplay)
}

do {
    if (-not $Once) { Clear-Host }
    try {
        Show-MonitorSnapshot
    } catch {
        Write-Host ("MONITOR READ ERROR: {0}" -f $_.Exception.Message) -ForegroundColor Red
    }
    if (-not $Once) { Start-Sleep -Seconds $IntervalSeconds }
} while (-not $Once)
