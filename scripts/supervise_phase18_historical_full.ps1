[CmdletBinding()]
param(
    [ValidateSet(60)] [int]$CheckIntervalSeconds = 60,
    [ValidateSet(3)] [int]$MaxConsecutiveRecoveries = 3,
    [ValidateRange(10,300)] [int]$RunnerPollSeconds = 20,
    [string]$FixturePath,
    [string]$FixtureOutputPath,
    [switch]$StartFromValidatedPreflight
)

$ErrorActionPreference = 'Stop'
$projectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
. (Join-Path $PSScriptRoot 'set_urbancool_e_drive_env.ps1') -ProjectRoot $projectRoot

$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
$runner = Join-Path $projectRoot 'scripts\run_phase18_historical_full.py'
$quotaRefreshScript = Join-Path $projectRoot 'scripts\refresh_phase18_stage3_noncommercial_quota.py'
$launcher = Join-Path $projectRoot 'scripts\start_phase18_historical_full_runner.ps1'
$reportRoot = Join-Path $projectRoot 'reports\phase18_annual'
$logRoot = Join-Path $reportRoot 'historical_full_runtime_logs'
$statePath = Join-Path $reportRoot 'historical_full_execution_state.json'
$registryPath = Join-Path $reportRoot 'historical_full_task_registry.json'
$usagePath = Join-Path $reportRoot 'historical_full_resource_usage.json'
$preflightPath = Join-Path $reportRoot 'historical_full_remote_preflight.json'
$authorizationPath = Join-Path $reportRoot 'historical_stage3_tranche3_authorization.json'
$runtimeSessionPath = Join-Path $reportRoot 'historical_stage3_tranche3_runtime_session.json'
$quotaRefreshPath = Join-Path $reportRoot 'historical_stage3_noncommercial_runtime_quota_refresh.json'
$emergencyPausePath = Join-Path $reportRoot 'HISTORICAL_FULL_EMERGENCY_PAUSE.json'
$storageStopPath = Join-Path $reportRoot 'HISTORICAL_FULL_STORAGE_STOP.json'
$supervisorStatePath = Join-Path $logRoot 'auto_recovery_supervisor_state.json'
$supervisorOwnerPath = Join-Path $logRoot 'auto_recovery_supervisor_owner.json'
$supervisorLogPath = Join-Path $logRoot 'auto_recovery_supervisor.jsonl'
$supervisorMutexName = 'Local\UrbanCool_Phase18_Historical_Full_AutoRecovery'
$backoffSeconds = @(60,120,300)
$stableResetSeconds = 600
$expectedAuthorizationHash = '0926E21E09B2E6FFE8B42061980A4840F9B4139A70A6E063C2B6423DA45725C5'
$expectedQuotaBaseHash = '001D6987C78F121CA965F5E9173C618F079666AD5EF7F3D059EF42A6CD79D56D'

New-Item -ItemType Directory -Path $logRoot -Force | Out-Null

function Get-UtcNow { (Get-Date).ToUniversalTime().ToString('o') }

function Get-UrbanCoolFileSha256 {
    param([Parameter(Mandatory=$true)][string]$LiteralPath)
    $stream = [System.IO.File]::OpenRead($LiteralPath)
    $sha256 = [System.Security.Cryptography.SHA256]::Create()
    try {
        return ([System.BitConverter]::ToString($sha256.ComputeHash($stream))).Replace('-', '').ToUpperInvariant()
    } finally {
        $sha256.Dispose(); $stream.Dispose()
    }
}

function ConvertTo-UrbanCoolUtc {
    param([Parameter(Mandatory=$true)][object]$Value)
    $parsed = [datetimeoffset]::MinValue
    $styles = [System.Globalization.DateTimeStyles]::AssumeUniversal -bor [System.Globalization.DateTimeStyles]::AdjustToUniversal
    if ([datetimeoffset]::TryParse([string]$Value, [System.Globalization.CultureInfo]::InvariantCulture, $styles, [ref]$parsed)) {
        return $parsed.UtcDateTime
    }
    throw "Invalid UTC timestamp: $Value"
}

function Read-UrbanCoolJson {
    param([Parameter(Mandatory=$true)][string]$LiteralPath)
    if (-not (Test-Path -LiteralPath $LiteralPath -PathType Leaf)) { throw "Missing required file: $LiteralPath" }
    Get-Content -LiteralPath $LiteralPath -Raw | ConvertFrom-Json
}

function Write-UrbanCoolJsonAtomic {
    param([Parameter(Mandatory=$true)][string]$LiteralPath,[Parameter(Mandatory=$true)][object]$Value)
    $temporary = "$LiteralPath.$PID.$([guid]::NewGuid().ToString('N')).tmp"
    [System.IO.File]::WriteAllText($temporary, ($Value | ConvertTo-Json -Depth 12), (New-Object System.Text.UTF8Encoding($false)))
    Move-Item -LiteralPath $temporary -Destination $LiteralPath -Force
}

function Write-SupervisorEvent {
    param([Parameter(Mandatory=$true)][string]$Event,[hashtable]$Data=@{})
    $record = [ordered]@{ checked_at_utc=Get-UtcNow; event=$Event; supervisor_pid=$PID }
    foreach($entry in $Data.GetEnumerator()){ $record[$entry.Key]=$entry.Value }
    Add-Content -LiteralPath $supervisorLogPath -Value ($record | ConvertTo-Json -Compress -Depth 10) -Encoding UTF8
}

function Get-RecoveryClassification {
    param(
        [Parameter(Mandatory=$true)][object]$State,
        [object]$LauncherExitEvidence=$null
    )
    if ($State.status -eq 'CANONICAL_STAGE3_TRANCHE3_COMPLETE_AWAITING_APPROVAL' -or
        $State.stage_gates.'3' -eq 'TRANCHE3_PASS_AWAITING_APPROVAL') { return 'COMPLETE' }
    $blocker = $State.blocker
    if ($State.status -eq 'PAUSED_TRANSIENT_API_UNAVAILABLE' -and
        $null -ne $blocker -and
        $blocker.reason -eq 'READ_ONLY_EARTH_ENGINE_API_TRANSIENT_RETRIES_EXHAUSTED' -and
        [bool]$blocker.export_retry_performed -eq $false -and
        [bool]$blocker.safe_resume_requires_remote_reconciliation -eq $true -and
        @('INITIAL_RECONCILIATION_OR_PREFLIGHT','POLL_RECONCILIATION','PRE_SUBMISSION_READ_ONLY_VALIDATION') -contains [string]$blocker.phase) {
        return 'CLASSIFIED_TRANSIENT'
    }
    if ($State.status -eq 'PAUSED_STAGE3_QUOTA_GATE') {
        $code = [string]$blocker.code
        if ($code -eq 'QUOTA_EVIDENCE_STALE') { return 'QUOTA_EVIDENCE_STALE' }
        if ($code -eq 'QUOTA_EXHAUSTION_OR_RESTRICTED') { return 'QUOTA_EXHAUSTION_OR_RESTRICTED' }
        if ($code -eq 'QUOTA_AUTHORIZATION_FAILURE') { return 'QUOTA_AUTHORIZATION_FAILURE' }
        return 'QUOTA_GATE_UNKNOWN'
    }
    if ($null -ne $LauncherExitEvidence) {
        if ($LauncherExitEvidence.failure_class -eq 'RESOURCE_MEMORY_FAILURE') {
            return 'RESOURCE_MEMORY_FAILURE'
        }
        if ($LauncherExitEvidence.failure_class -eq 'TRANSIENT_TRANSPORT_PROCESS_EXIT') {
            return 'CLASSIFIED_TRANSIENT_PROCESS_EXIT'
        }
        return 'PROCESS_EXIT_NON_RECOVERABLE_OR_UNKNOWN'
    }
    return 'NON_RECOVERABLE_OR_UNKNOWN'
}

function Test-TransientTransportLog {
    param([Parameter(Mandatory=$true)][string]$LiteralPath)
    if (-not (Test-Path -LiteralPath $LiteralPath -PathType Leaf)) { return $false }
    $tail = (Get-Content -LiteralPath $LiteralPath -Tail 240 -ErrorAction SilentlyContinue) -join "`n"
    return ($tail -match '(?i)(NameResolutionError|failed to resolve|getaddrinfo failed|temporarily unavailable|timed out|timeout|connection reset|HTTP[^\r\n]*(502|503|504))')
}

function Get-LauncherExitEvidence {
    param([Parameter(Mandatory=$true)][int]$WrapperPid)
    foreach ($file in @(Get-ChildItem -LiteralPath $logRoot -File -Filter '*.exit.json' | Sort-Object LastWriteTimeUtc -Descending)) {
        try { $exit = Read-UrbanCoolJson $file.FullName } catch { continue }
        if ([int]$exit.wrapper_pid -ne $WrapperPid) { continue }
        $failureClass = 'PROCESS_EXIT_UNKNOWN'
        $tail = ''
        if ($exit.log_path -and (Test-Path -LiteralPath $exit.log_path -PathType Leaf)) {
            $tail = (Get-Content -LiteralPath $exit.log_path -Tail 240 -ErrorAction SilentlyContinue) -join "`n"
            if ($tail -match '(?m)^MemoryError\s*$') {
                $failureClass = 'RESOURCE_MEMORY_FAILURE'
            } elseif ($tail -match '(?i)(NameResolutionError|failed to resolve|getaddrinfo failed|temporarily unavailable|timed out|timeout|connection reset|HTTP[^\r\n]*(502|503|504))') {
                $failureClass = 'TRANSIENT_TRANSPORT_PROCESS_EXIT'
            }
        }
        return [pscustomobject]@{
            exit_record=$file.FullName; wrapper_pid=[int]$exit.wrapper_pid
            exit_code=$exit.exit_code; exit_reason=[string]$exit.exit_reason
            failure_class=$failureClass; log_path=[string]$exit.log_path
        }
    }
    return [pscustomobject]@{
        exit_record=$null; wrapper_pid=$WrapperPid; exit_code=$null
        exit_reason='EXIT_RECORD_MISSING'; failure_class='PROCESS_EXIT_UNKNOWN'; log_path=$null
    }
}

function Get-LiveExecutionProcesses {
    @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        ($_.Name -match '^python(w)?\.exe$' -and $_.CommandLine -match 'run_phase18_historical_full\.py') -or
        ($_.Name -eq 'powershell.exe' -and $_.CommandLine -match 'start_phase18_historical_full_runner\.ps1')
    })
}

function Assert-QuotaRefreshEvidence {
    param([switch]$AllowStale)
    $quota = Read-UrbanCoolJson $quotaRefreshPath
    $quotaAge = ((Get-Date).ToUniversalTime() - (ConvertTo-UrbanCoolUtc $quota.checked_at_utc)).TotalSeconds
    $structuralPass = (
        $quota.status -eq 'PASS_STAGE3_NONCOMMERCIAL_RUNTIME_REFRESH' -and
        $quota.project -eq 'urbancool-ai-huit-2026' -and
        $quota.authorization_scope -eq 'STAGE3_TRANCHE3' -and
        $quota.stage3_authorization_sha256 -eq $expectedAuthorizationHash -and
        $quota.base_quota_evidence_sha256 -eq $expectedQuotaBaseHash -and
        $quota.registration_state -eq 'REGISTERED_NOT_COMMERCIALLY' -and
        [double]$quota.effective_monthly_quota_eecu_s -eq 540000.0 -and
        $null -ne $quota.effective_daily_eecu_cap_s -and
        $null -eq $quota.strict_current_month_usage_eecu_s -and
        $null -eq $quota.strict_remaining_monthly_quota_eecu_s -and
        [bool]$quota.cloud_monitoring_query_performed -eq $false -and
        [int]$quota.quota_or_restricted_mode_failure_count -eq 0 -and
        [bool]$quota.all_active_operations_known -eq $true -and
        [int]$quota.active_or_queued_operation_count -le 2 -and
        [int]$quota.hidden_operation_count -eq 0 -and
        [int]$quota.duplicate_operation_count -eq 0 -and
        [int]$quota.ambiguous_operation_count -eq 0 -and
        [bool]$quota.earth_engine_task_submitted -eq $false -and
        [bool]$quota.earth_engine_task_retried -eq $false -and
        [bool]$quota.earth_engine_task_cancelled -eq $false
    )
    if (-not $structuralPass -or $quotaAge -lt -5) {
        throw 'Quota evidence contains a quota, authorization, identity, or unknown failure.'
    }
    if ($AllowStale) {
        if ($quotaAge -le 86400) { throw 'Quota evidence is not stale; stale-only recovery refused.' }
    } elseif ($quotaAge -gt 86400) {
        throw 'Quota runtime evidence is stale.'
    }
    return $quota
}

function Assert-StaticRecoveryGates {
    param([switch]$AllowStaleQuota)
    if (Test-Path -LiteralPath $emergencyPausePath -PathType Leaf) { throw 'Emergency storage sentinel is active.' }
    if (Test-Path -LiteralPath $storageStopPath -PathType Leaf) { throw 'Persistent storage-stop sentinel is active.' }
    $live = Get-LiveExecutionProcesses
    if ($live.Count -gt 0) { throw "A canonical runner/wrapper is already active; duplicate launch refused. PID=$($live[0].ProcessId)" }

    $state = Read-UrbanCoolJson $statePath
    $authorization = Read-UrbanCoolJson $authorizationPath
    $session = Read-UrbanCoolJson $runtimeSessionPath
    $authorizationHash = Get-UrbanCoolFileSha256 $authorizationPath
    if ($authorizationHash -ne $expectedAuthorizationHash -or
        $authorization.status -ne 'APPROVED_CANONICAL_STAGE3_TRANCHE3' -or
        $authorization.scope -ne 'CURRENT_CANONICAL_STAGE3_TRANCHE3_ONLY' -or
        @($authorization.authorized_task_keys).Count -ne 500 -or
        [int]$authorization.remote_concurrency_ceiling -ne 2 -or
        [double]$authorization.incremental_stage3_tranche_budget_eecu_s -ne 6000.0 -or
        [double]$authorization.effective_internal_total_budget_eecu_s -ne 22000.0 -or
        [double]$authorization.per_attempt_planning_reserve_eecu_s -ne 15.0 -or
        [bool]$authorization.automatic_next_tranche_transition -ne $false -or
        [int]$authorization.remaining_stage3_tasks_authorized -ne 0) {
        throw 'Pinned Stage 3 tranche-3 authorization gate failed.'
    }
    if ($state.active_stage3_authorization_sha256 -ne $authorizationHash -or
        $session.authorization_sha256 -ne $authorizationHash) {
        throw 'Execution state/runtime session does not match the pinned authorization.'
    }
    if ((ConvertTo-UrbanCoolUtc $session.deadline_utc) -le (Get-Date).ToUniversalTime()) { throw 'Original runtime authorization deadline has expired.' }
    Assert-QuotaRefreshEvidence -AllowStale:$AllowStaleQuota | Out-Null
    $eFree = (Get-PSDrive -Name E).Free
    $cFree = (Get-PSDrive -Name C).Free
    if ($eFree -lt 20GB -or $cFree -lt 5GB) { throw 'Storage headroom gate failed.' }
    $operatingSystem = Get-CimInstance Win32_OperatingSystem
    $freeVirtualBytes = [int64]$operatingSystem.FreeVirtualMemory * 1KB
    $freePhysicalBytes = [int64]$operatingSystem.FreePhysicalMemory * 1KB
    if ($freeVirtualBytes -lt 4GB -or $freePhysicalBytes -lt 512MB) {
        throw 'Local memory headroom gate failed; automatic recovery is forbidden.'
    }
    if (@($state.tasks | Where-Object { $_.status -in @('FAILED_BLOCKED','SUBMISSION_AMBIGUOUS','ASSET_RECONCILIATION_REQUIRED') }).Count -gt 0) {
        throw 'Blocked, ambiguous, collision, or unresolved intent state forbids automatic recovery.'
    }
    return $state
}

function Invoke-LoggedProcess {
    param([Parameter(Mandatory=$true)][string]$FilePath,[Parameter(Mandatory=$true)][string[]]$ArgumentList,[Parameter(Mandatory=$true)][string]$Name)
    $stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssfffZ')
    $stdout = Join-Path $logRoot "supervisor_${Name}_${stamp}.stdout.log"
    $stderr = Join-Path $logRoot "supervisor_${Name}_${stamp}.stderr.log"
    $process = Start-Process -FilePath $FilePath -ArgumentList $ArgumentList -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -Wait -PassThru
    [pscustomobject]@{ ExitCode=$process.ExitCode; Stdout=$stdout; Stderr=$stderr }
}

function Invoke-PreflightOnly {
    $preflight = Invoke-LoggedProcess -FilePath $python -ArgumentList @($runner,'preflight','--allow-existing-active') -Name 'preflight'
    if ($preflight.ExitCode -ne 0) {
        if (Test-TransientTransportLog $preflight.Stderr) { return [pscustomobject]@{Status='TRANSIENT';Phase='PREFLIGHT';Evidence=$preflight.Stderr} }
        return [pscustomobject]@{Status='BLOCKED';Phase='PREFLIGHT';Evidence=$preflight.Stderr}
    }
    $evidence = Read-UrbanCoolJson $preflightPath
    if ($evidence.status -ne 'PASS' -or @($evidence.hidden_remote_tasks).Count -ne 0 -or @($evidence.asset_collisions).Count -ne 0) {
        return [pscustomobject]@{Status='BLOCKED';Phase='PREFLIGHT_EVIDENCE';Evidence=$preflightPath}
    }
    # Re-read durable local ledgers after reconciliation. Missing accounting or
    # registry files are hard stops, never transient recoveries.
    Read-UrbanCoolJson $registryPath | Out-Null
    Read-UrbanCoolJson $usagePath | Out-Null
    return [pscustomobject]@{Status='PASS';Phase='READY';Evidence=$preflightPath}
}

function Invoke-ReconcileAndPreflight {
    Assert-StaticRecoveryGates | Out-Null
    $reconcile = Invoke-LoggedProcess -FilePath $python -ArgumentList @($runner,'reconcile') -Name 'reconcile'
    if ($reconcile.ExitCode -ne 0) {
        if (Test-TransientTransportLog $reconcile.Stderr) { return [pscustomobject]@{Status='TRANSIENT';Phase='RECONCILE';Evidence=$reconcile.Stderr} }
        return [pscustomobject]@{Status='BLOCKED';Phase='RECONCILE';Evidence=$reconcile.Stderr}
    }
    return Invoke-PreflightOnly
}

function Invoke-StaleQuotaRecovery {
    # Staleness is the only permitted quota recovery. Reconcile first, then
    # perform the canonical live probe, then require the full preflight.
    Assert-StaticRecoveryGates -AllowStaleQuota | Out-Null
    $reconcile = Invoke-LoggedProcess -FilePath $python -ArgumentList @($runner,'reconcile') -Name 'quota_stale_reconcile'
    if ($reconcile.ExitCode -ne 0) {
        if (Test-TransientTransportLog $reconcile.Stderr) { return [pscustomobject]@{Status='TRANSIENT';Phase='QUOTA_STALE_RECONCILE';Evidence=$reconcile.Stderr} }
        return [pscustomobject]@{Status='BLOCKED';Phase='QUOTA_STALE_RECONCILE';Evidence=$reconcile.Stderr}
    }
    $refresh = Invoke-LoggedProcess -FilePath $python -ArgumentList @($quotaRefreshScript) -Name 'quota_refresh'
    if ($refresh.ExitCode -ne 0) {
        # A live FAIL report is never treated as transport-transient merely
        # because it includes a quota/HTTP status string.
        if (Test-TransientTransportLog $refresh.Stderr) { return [pscustomobject]@{Status='TRANSIENT';Phase='QUOTA_REFRESH_TRANSPORT';Evidence=$refresh.Stderr} }
        return [pscustomobject]@{Status='BLOCKED';Phase='QUOTA_REFRESH_LIVE_FAIL';Evidence=$quotaRefreshPath}
    }
    try { Assert-QuotaRefreshEvidence | Out-Null } catch {
        return [pscustomobject]@{Status='BLOCKED';Phase='QUOTA_REFRESH_EVIDENCE';Evidence=$_.Exception.Message}
    }
    return Invoke-PreflightOnly
}

function Assert-ValidatedPreflight {
    Assert-StaticRecoveryGates | Out-Null
    $evidence = Read-UrbanCoolJson $preflightPath
    $checked = ConvertTo-UrbanCoolUtc $evidence.checked_at_utc
    if ($evidence.status -ne 'PASS' -or ((Get-Date).ToUniversalTime() - $checked).TotalMinutes -gt 5 -or
        @($evidence.hidden_remote_tasks).Count -ne 0 -or @($evidence.asset_collisions).Count -ne 0) {
        throw 'The supplied canonical preflight is not a fresh PASS.'
    }
    Read-UrbanCoolJson $registryPath | Out-Null
    Read-UrbanCoolJson $usagePath | Out-Null
    return [pscustomobject]@{Status='PASS';Phase='VALIDATED_PREFLIGHT';Evidence=$preflightPath}
}

function Start-CanonicalRunner {
    $stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssfffZ')
    $stdout = Join-Path $logRoot "supervisor_launcher_${stamp}.stdout.log"
    $stderr = Join-Path $logRoot "supervisor_launcher_${stamp}.stderr.log"
    Start-Process -FilePath 'powershell.exe' -ArgumentList @(
        '-NoProfile','-ExecutionPolicy','Bypass','-File',$launcher,
        '-PollSeconds',[string]$RunnerPollSeconds
    ) -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
}

function Invoke-FixtureSimulation {
    param([Parameter(Mandatory=$true)][string]$Path,[Parameter(Mandatory=$true)][string]$OutputPath)
    $fixture = Read-UrbanCoolJson $Path
    $consecutive = 0
    $decisions = @()
    foreach($event in @($fixture.events)) {
        $classification = Get-RecoveryClassification $event $event.launcher_exit_evidence
        if ($classification -in @('CLASSIFIED_TRANSIENT','CLASSIFIED_TRANSIENT_PROCESS_EXIT','QUOTA_EVIDENCE_STALE')) {
            if ($consecutive -ge $MaxConsecutiveRecoveries) {
                $decisions += [pscustomobject]@{classification=$classification;action='STOP_MAX_RECOVERIES';backoff_seconds=$null}
                break
            }
            $backoff = $backoffSeconds[$consecutive]
            $consecutive++
            $action = if ($classification -eq 'QUOTA_EVIDENCE_STALE') {'RECONCILE_REFRESH_PREFLIGHT_THEN_RESUME'} else {'RECONCILE_PREFLIGHT_THEN_RESUME'}
            $decisions += [pscustomobject]@{classification=$classification;action=$action;backoff_seconds=$backoff}
        } elseif ($classification -eq 'COMPLETE') {
            $decisions += [pscustomobject]@{classification=$classification;action='STOP_COMPLETE';backoff_seconds=$null}
            break
        } else {
            $decisions += [pscustomobject]@{classification=$classification;action='STOP_NON_RECOVERABLE_OR_UNKNOWN';backoff_seconds=$null}
            break
        }
    }
    Write-UrbanCoolJsonAtomic -LiteralPath $OutputPath -Value ([ordered]@{
        status='FIXTURE_COMPLETE'; check_interval_seconds=$CheckIntervalSeconds
        maximum_consecutive_recoveries=$MaxConsecutiveRecoveries; decisions=$decisions
        external_process_started=$false; production_state_modified=$false
    })
}

if ($FixturePath) {
    if (-not $FixtureOutputPath) { throw '-FixtureOutputPath is required with -FixturePath.' }
    Invoke-FixtureSimulation -Path $FixturePath -OutputPath $FixtureOutputPath
    exit 0
}

$mutex = New-Object System.Threading.Mutex($false,$supervisorMutexName)
$hasMutex = $false
$launcherProcess = $null
$supervisorToken = [guid]::NewGuid().ToString('N')
$consecutiveRecoveries = 0
$lastLaunchUtc = $null
$lastRecoveryReason = 'INITIAL_LAUNCH'
try {
    try { $hasMutex = $mutex.WaitOne(0) } catch [System.Threading.AbandonedMutexException] { $hasMutex = $true }
    if (-not $hasMutex) { throw 'Another Historical Full auto-recovery supervisor is already active.' }
    Write-UrbanCoolJsonAtomic -LiteralPath $supervisorOwnerPath -Value ([ordered]@{
        token=$supervisorToken; supervisor_pid=$PID; started_at_utc=Get-UtcNow
        check_interval_seconds=$CheckIntervalSeconds; maximum_consecutive_recoveries=$MaxConsecutiveRecoveries
        backoff_seconds=$backoffSeconds; runtime_root=$env:URBANCOOL_RUNTIME_ROOT
    })
    Write-SupervisorEvent -Event 'SUPERVISOR_STARTED' -Data @{check_interval_seconds=$CheckIntervalSeconds;backoff_seconds=$backoffSeconds}
    Write-UrbanCoolJsonAtomic -LiteralPath $supervisorStatePath -Value ([ordered]@{
        status='STARTING';checked_at_utc=Get-UtcNow;supervisor_pid=$PID;launcher_pid=$null
        consecutive_recoveries=$consecutiveRecoveries;last_recovery_reason=$lastRecoveryReason
    })

    while ($true) {
        $gate = if ($StartFromValidatedPreflight) { Assert-ValidatedPreflight } else { Invoke-ReconcileAndPreflight }
        $StartFromValidatedPreflight = $false
        if ($gate.Status -eq 'PASS') { break }
        if ($gate.Status -ne 'TRANSIENT') { throw "Initial recovery gates did not pass: $($gate.Status) $($gate.Phase) $($gate.Evidence)" }
        if ($consecutiveRecoveries -ge $MaxConsecutiveRecoveries) { throw 'Initial recovery gates exhausted the three classified-transient recoveries.' }
        $backoff = $backoffSeconds[$consecutiveRecoveries]
        $consecutiveRecoveries++
        Write-SupervisorEvent -Event 'INITIAL_GATE_TRANSIENT_BACKOFF' -Data @{recovery_number=$consecutiveRecoveries;backoff_seconds=$backoff;phase=$gate.Phase;evidence=$gate.Evidence}
        Start-Sleep -Seconds $backoff
    }
    $launcherProcess = Start-CanonicalRunner
    $lastLaunchUtc = (Get-Date).ToUniversalTime()
    Write-SupervisorEvent -Event 'CANONICAL_LAUNCH_STARTED' -Data @{launcher_pid=$launcherProcess.Id;recovery_number=0;preflight=$gate.Evidence}

    while ($true) {
        Start-Sleep -Seconds $CheckIntervalSeconds
        $session = Read-UrbanCoolJson $runtimeSessionPath
        if ((ConvertTo-UrbanCoolUtc $session.deadline_utc) -le (Get-Date).ToUniversalTime()) {
            Write-SupervisorEvent -Event 'SUPERVISOR_STOPPED_DEADLINE' -Data @{deadline_utc=$session.deadline_utc}
            break
        }
        $launcherProcess.Refresh()
        if (-not $launcherProcess.HasExited) {
            $aliveSeconds = ((Get-Date).ToUniversalTime() - $lastLaunchUtc).TotalSeconds
            if ($aliveSeconds -ge $stableResetSeconds -and $consecutiveRecoveries -ne 0) {
                $consecutiveRecoveries = 0
                Write-SupervisorEvent -Event 'RECOVERY_COUNTER_RESET_AFTER_STABLE_RUN' -Data @{stable_seconds=$aliveSeconds}
            }
            Write-UrbanCoolJsonAtomic -LiteralPath $supervisorStatePath -Value ([ordered]@{
                status='RUNNER_ACTIVE';checked_at_utc=Get-UtcNow;supervisor_pid=$PID;launcher_pid=$launcherProcess.Id
                consecutive_recoveries=$consecutiveRecoveries;deadline_utc=$session.deadline_utc
                last_recovery_reason=$lastRecoveryReason
            })
            continue
        }

        $state = Read-UrbanCoolJson $statePath
        $exitEvidence = Get-LauncherExitEvidence -WrapperPid $launcherProcess.Id
        $classification = Get-RecoveryClassification $state $exitEvidence
        $lastRecoveryReason = $classification
        Write-UrbanCoolJsonAtomic -LiteralPath $supervisorStatePath -Value ([ordered]@{
            status='RUNNER_EXITED';checked_at_utc=Get-UtcNow;supervisor_pid=$PID;launcher_pid=$launcherProcess.Id
            consecutive_recoveries=$consecutiveRecoveries;last_recovery_reason=$lastRecoveryReason
            exit_evidence=$exitEvidence
        })
        Write-SupervisorEvent -Event 'CANONICAL_LAUNCH_EXITED' -Data @{launcher_pid=$launcherProcess.Id;exit_code=$exitEvidence.exit_code;exit_reason=$exitEvidence.exit_reason;exit_record=$exitEvidence.exit_record;failure_class=$exitEvidence.failure_class;classification=$classification;state_status=$state.status}
        if ($classification -eq 'COMPLETE') {
            Write-SupervisorEvent -Event 'SUPERVISOR_STOPPED_TRANCHE_COMPLETE' -Data @{state_status=$state.status}
            break
        }
        if ($classification -notin @('CLASSIFIED_TRANSIENT','CLASSIFIED_TRANSIENT_PROCESS_EXIT','QUOTA_EVIDENCE_STALE')) {
            Write-SupervisorEvent -Event 'SUPERVISOR_STOPPED_NON_RECOVERABLE_OR_UNKNOWN' -Data @{state_status=$state.status;blocker=$state.blocker}
            Write-UrbanCoolJsonAtomic -LiteralPath $supervisorStatePath -Value ([ordered]@{
                status='STOPPED_FAIL_CLOSED';checked_at_utc=Get-UtcNow;supervisor_pid=$PID;launcher_pid=$launcherProcess.Id
                consecutive_recoveries=$consecutiveRecoveries;last_recovery_reason=$lastRecoveryReason
                exit_evidence=$exitEvidence
            })
            break
        }
        if ($consecutiveRecoveries -ge $MaxConsecutiveRecoveries) {
            Write-SupervisorEvent -Event 'SUPERVISOR_STOPPED_MAX_RECOVERIES' -Data @{consecutive_recoveries=$consecutiveRecoveries}
            break
        }

        $stopSupervisor = $false
        while ($true) {
            if ($consecutiveRecoveries -ge $MaxConsecutiveRecoveries) {
                Write-SupervisorEvent -Event 'SUPERVISOR_STOPPED_MAX_RECOVERIES' -Data @{consecutive_recoveries=$consecutiveRecoveries}
                $stopSupervisor = $true
                break
            }
            $backoff = $backoffSeconds[$consecutiveRecoveries]
            $consecutiveRecoveries++
            Write-SupervisorEvent -Event 'CLASSIFIED_RECOVERY_BACKOFF' -Data @{recovery_number=$consecutiveRecoveries;backoff_seconds=$backoff;classification=$classification;phase=$state.blocker.phase}
            Start-Sleep -Seconds $backoff
            $gate = if ($classification -eq 'QUOTA_EVIDENCE_STALE') { Invoke-StaleQuotaRecovery } else { Invoke-ReconcileAndPreflight }
            if ($gate.Status -eq 'PASS') { break }
            if ($gate.Status -eq 'TRANSIENT') {
                Write-SupervisorEvent -Event 'RECOVERY_GATE_TRANSIENT' -Data @{recovery_number=$consecutiveRecoveries;phase=$gate.Phase;evidence=$gate.Evidence}
                continue
            }
            Write-SupervisorEvent -Event 'SUPERVISOR_STOPPED_GATE_BLOCKED' -Data @{recovery_number=$consecutiveRecoveries;phase=$gate.Phase;evidence=$gate.Evidence}
            $stopSupervisor = $true
            break
        }
        if ($stopSupervisor) { break }
        $launcherProcess = Start-CanonicalRunner
        $lastLaunchUtc = (Get-Date).ToUniversalTime()
        $lastRecoveryReason = $classification
        Write-SupervisorEvent -Event 'CANONICAL_RECOVERY_LAUNCH_STARTED' -Data @{launcher_pid=$launcherProcess.Id;recovery_number=$consecutiveRecoveries;preflight=$gate.Evidence}
    }
} catch {
    Write-SupervisorEvent -Event 'SUPERVISOR_EXCEPTION_STOP' -Data @{error=$_.Exception.ToString()}
    [Console]::Error.WriteLine($_.Exception.ToString())
    exit 1
} finally {
    if ($hasMutex) { try { $mutex.ReleaseMutex() } catch {} }
    $mutex.Dispose()
    if (Test-Path -LiteralPath $supervisorOwnerPath -PathType Leaf) {
        try {
            $owner = Read-UrbanCoolJson $supervisorOwnerPath
            if ($owner.token -eq $supervisorToken) { Remove-Item -LiteralPath $supervisorOwnerPath -Force }
        } catch {}
    }
}
exit 0
