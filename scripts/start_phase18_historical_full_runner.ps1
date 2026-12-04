[CmdletBinding()]
param(
    [ValidateRange(1, 6480)] [int]$MaxRuntimeMinutes = 6480,
    [ValidateRange(10, 300)] [int]$PollSeconds = 20,
    [switch]$MutexProbeOnly,
    [ValidateRange(0, 30)] [int]$MutexProbeHoldSeconds = 0,
    [switch]$MutexProbeThrowAfterAcquire
)

$ErrorActionPreference = 'Stop'
$projectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$runtimeEnvScript = Join-Path $PSScriptRoot 'set_urbancool_e_drive_env.ps1'
. $runtimeEnvScript -ProjectRoot $projectRoot
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
$runner = Join-Path $projectRoot 'scripts\run_phase18_historical_full.py'
$storageWatcherScript = Join-Path $projectRoot 'scripts\watch_phase18_historical_storage.ps1'
$reportRoot = Join-Path $projectRoot 'reports\phase18_annual'
$manifestPath = Join-Path $reportRoot 'historical_full_execution_manifest.json'
$stage2AuthorizationPath = Join-Path $reportRoot 'historical_full_stage2_authorization.json'
$stage2NoncommercialAuthorizationPath = Join-Path $reportRoot 'historical_stage2_noncommercial_bounded_authorization.json'
$stage2ResourceRecoveryAuthorizationPath = Join-Path $reportRoot 'historical_stage2_resource_recovery_authorization.json'
$quotaVerificationPath = Join-Path $reportRoot 'historical_stage2_quota_verification_20261130.json'
$stage3AuthorizationPath = Join-Path $reportRoot 'historical_stage3_tranche2_authorization.json'
$stage3Tranche2ResourceRecoveryAuthorizationPath = Join-Path $reportRoot 'historical_stage3_tranche2_resource_recovery_authorization.json'
$stage3QuotaVerificationPath = Join-Path $reportRoot 'historical_stage3_quota_verification_20261201.json'
$stage3QuotaRefreshPath = Join-Path $reportRoot 'historical_stage3_noncommercial_runtime_quota_refresh.json'
$stage3RuntimeRecoveryAuthorizationPath = Join-Path $reportRoot 'historical_stage3_runtime_limit_recovery_authorization.json'
$stage3RuntimeRecoverySessionPath = Join-Path $reportRoot 'historical_stage3_runtime_limit_recovery_session.json'
$stage3ResourceGateRecoveryAuthorizationPath = Join-Path $reportRoot 'historical_stage3_resource_gate_recovery_authorization.json'
$stage3ResourceGateRecoverySessionPath = Join-Path $reportRoot 'historical_stage3_resource_gate_recovery_session.json'
$stage3Tranche2SessionPath = Join-Path $reportRoot 'historical_stage3_tranche2_runtime_session.json'
$expectedStage3RuntimeRecoveryAuthorizationHash = 'BF62E9967AE9BE19550EB2C3CB9B944A2D2FA9B42F9C615B54E735555C68690E'
$expectedStage3ResourceGateRecoveryAuthorizationHash = '38D8F1C2F8BF75351AA727DCAFBDBDA352D1B3018F63E7C603220AB95E24C69F'
$expectedStage3Tranche2ResourceRecoveryAuthorizationHash = '044B7BAD6EFAEF4C305233AAE5D45BE28AE1FB0843B21ADFB547AA30CDC2E165'
$emergencyPausePath = Join-Path $reportRoot 'HISTORICAL_FULL_EMERGENCY_PAUSE.json'
$storageStopPath = Join-Path $reportRoot 'HISTORICAL_FULL_STORAGE_STOP.json'
$statePath = Join-Path $reportRoot 'historical_full_execution_state.json'
$logRoot = Join-Path $reportRoot 'historical_full_runtime_logs'
$mutexName = 'Local\UrbanCool_Phase18_Historical_Full_Runner'
$ownerPath = Join-Path $logRoot 'runner_mutex_owner.json'
$token = [guid]::NewGuid().ToString('N')
$mutex = New-Object System.Threading.Mutex($false, $mutexName)
$hasMutex = $false
$abandonedRecovered = $false
$released = $false
$exitCode = 1
$reason = 'STARTUP_FAILURE'
$failure = $null
$logPath = $null
$storageWatcherProcess = $null
$storageWatcherStdout = $null
$storageWatcherStderr = $null
$started = (Get-Date).ToUniversalTime().ToString('o')
$runtimeDeadline = ([datetime]::Parse($started)).AddMinutes($MaxRuntimeMinutes).ToUniversalTime().ToString('o')
$runtimeSessionPath = $stage3Tranche2SessionPath

function Get-HistoricalRunnerProcess {
    @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $_.Name -match '^python(w)?\.exe$' -and $_.CommandLine -match 'run_phase18_historical_full\.py'
    })
}

function Get-HistoricalStorageWatcherProcess {
    @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $_.Name -eq 'powershell.exe' -and $_.CommandLine -match 'watch_phase18_historical_storage\.ps1'
    })
}

try {
    try { $hasMutex = $mutex.WaitOne(0) }
    catch [System.Threading.AbandonedMutexException] { $hasMutex = $true; $abandonedRecovered = $true }
    if (-not $hasMutex) { throw "Another full-historical runner wrapper owns $mutexName." }
    New-Item -ItemType Directory -Path $logRoot -Force | Out-Null
    [ordered]@{
        mutex_name=$mutexName; token=$token; wrapper_pid=$PID
        acquired_at_utc=(Get-Date).ToUniversalTime().ToString('o')
        runtime_started_at_utc=$started; runtime_deadline_utc=$runtimeDeadline
        max_runtime_minutes=$MaxRuntimeMinutes; poll_seconds=$PollSeconds
        abandoned_mutex_recovered=$abandonedRecovered; invocation=$MyInvocation.Line
    } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $ownerPath -Encoding UTF8
    if ($MutexProbeThrowAfterAcquire) { throw 'Intentional full-historical mutex probe exception.' }
    if ($MutexProbeOnly) {
        if ($MutexProbeHoldSeconds -gt 0) { Start-Sleep -Seconds $MutexProbeHoldSeconds }
        $exitCode = 0; $reason = 'MUTEX_PROBE_COMPLETE'
    } else {
        if (Test-Path -LiteralPath $emergencyPausePath -PathType Leaf) {
            throw "Emergency pause is active: $emergencyPausePath. Explicit disk-clearance approval is required before restart."
        }
        if (Test-Path -LiteralPath $storageStopPath -PathType Leaf) {
            throw "Persistent storage stop is active: $storageStopPath. Explicit disk-clearance approval is required before restart."
        }
        $live = Get-HistoricalRunnerProcess
        if ($live.Count -gt 0) {
            $details = ($live | ForEach-Object { "PID=$($_.ProcessId) $($_.CommandLine)" }) -join [Environment]::NewLine
            throw "A full-historical Python runner is already active:$([Environment]::NewLine)$details"
        }
        $liveWatchers = Get-HistoricalStorageWatcherProcess
        if ($liveWatchers.Count -gt 0) {
            $details = ($liveWatchers | ForEach-Object { "PID=$($_.ProcessId) $($_.CommandLine)" }) -join [Environment]::NewLine
            throw "A historical storage watcher is already active:$([Environment]::NewLine)$details"
        }
        foreach ($required in @($python,$runner,$runtimeEnvScript,$storageWatcherScript,$manifestPath,$stage2AuthorizationPath,$stage2NoncommercialAuthorizationPath,$stage2ResourceRecoveryAuthorizationPath,$quotaVerificationPath,$stage3AuthorizationPath,$stage3Tranche2ResourceRecoveryAuthorizationPath,$stage3QuotaVerificationPath,$stage3QuotaRefreshPath)) {
            if (-not (Test-Path -LiteralPath $required -PathType Leaf)) { throw "Required file missing: $required" }
        }
        if ($false -and $MaxRuntimeMinutes -gt 720) {
            if (-not (Test-Path -LiteralPath $stage3RuntimeRecoveryAuthorizationPath -PathType Leaf)) {
                throw "Runtime recovery authorization missing: $stage3RuntimeRecoveryAuthorizationPath"
            }
            if (Test-Path -LiteralPath $stage3RuntimeRecoverySessionPath -PathType Leaf) {
                $priorRuntimeSessionHash = (Get-FileHash -LiteralPath $stage3RuntimeRecoverySessionPath -Algorithm SHA256).Hash.ToUpperInvariant()
                $priorRuntimeSession = Get-Content -LiteralPath $stage3RuntimeRecoverySessionPath -Raw | ConvertFrom-Json
                if (-not (Test-Path -LiteralPath $stage3ResourceGateRecoveryAuthorizationPath -PathType Leaf)) {
                    throw "The original runtime recovery session is consumed and no resource-gate continuation is authorized."
                }
                if (Test-Path -LiteralPath $stage3ResourceGateRecoverySessionPath -PathType Leaf) {
                    throw "The one authorized Stage 3 resource-gate continuation has already been consumed: $stage3ResourceGateRecoverySessionPath"
                }
                $continuationHash = (Get-FileHash -LiteralPath $stage3ResourceGateRecoveryAuthorizationPath -Algorithm SHA256).Hash.ToUpperInvariant()
                $continuation = Get-Content -LiteralPath $stage3ResourceGateRecoveryAuthorizationPath -Raw | ConvertFrom-Json
                if ($continuationHash -ne $expectedStage3ResourceGateRecoveryAuthorizationHash -or
                    $continuation.status -ne 'APPROVED_STAGE3_TRANCHE1_RESOURCE_GATE_RECOVERY' -or
                    $continuation.base_stage3_tranche1_authorization_sha256 -ne '44CFDB481778CE20804735F8CEB461717CB933E1ABEDF9531D3AA2AA405AB956' -or
                    $continuation.base_runtime_recovery_authorization_sha256 -ne $expectedStage3RuntimeRecoveryAuthorizationHash -or
                    $continuation.prior_runtime_session_sha256 -ne $priorRuntimeSessionHash -or
                    $priorRuntimeSession.status -ne 'CONSUMED' -or
                    $priorRuntimeSession.exit_reason -ne 'PAUSED_BOUNDED_STAGE1_RESOURCE_GATE' -or
                    [int]$continuation.maximum_runtime_minutes -ne 2160 -or
                    [bool]$continuation.runtime_safety_gate_disabled -ne $false -or
                    [int]$continuation.runtime_continuation_sessions_authorized -ne 1 -or
                    [double]$continuation.incremental_stage3_tranche_budget_eecu_s -ne 750.0 -or
                    [double]$continuation.effective_internal_total_budget_eecu_s -ne 15000.0 -or
                    [int]$continuation.remote_concurrency_ceiling -ne 2 -or
                    [int]$continuation.maximum_attempts_per_task -ne 1 -or
                    [bool]$continuation.automatic_export_retry -ne $false -or
                    [bool]$continuation.cloud_monitoring_query_authorized -ne $false -or
                    [bool]$continuation.automatic_next_tranche_transition -ne $false -or
                    [int]$continuation.remaining_stage3_tasks_authorized -ne 0) {
                    throw 'Stage 3 resource-gate continuation authorization contract failed.'
                }
                $preservedDeadline = ([datetime]::Parse([string]$continuation.preserve_original_runtime_deadline_utc)).ToUniversalTime()
                $remainingMinutes = [Math]::Floor(($preservedDeadline - (Get-Date).ToUniversalTime()).TotalMinutes)
                if ($remainingMinutes -lt 1) { throw 'The previously authorized Stage 3 runtime deadline has expired.' }
                $MaxRuntimeMinutes = [Math]::Min([int]$MaxRuntimeMinutes, [int]$remainingMinutes)
                $runtimeDeadline = $preservedDeadline.ToString('o')
                $runtimeSessionPath = $stage3ResourceGateRecoverySessionPath
                $env:URBANCOOL_STAGE3_RESOURCE_GATE_RECOVERY_AUTHORIZATION_SHA256 = $continuationHash
                [ordered]@{
                    mutex_name=$mutexName; token=$token; wrapper_pid=$PID
                    acquired_at_utc=(Get-Date).ToUniversalTime().ToString('o')
                    runtime_started_at_utc=$started; runtime_deadline_utc=$runtimeDeadline
                    max_runtime_minutes=$MaxRuntimeMinutes; poll_seconds=$PollSeconds
                    abandoned_mutex_recovered=$abandonedRecovered; invocation=$MyInvocation.Line
                } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $ownerPath -Encoding UTF8
            }
            $runtimeRecoveryHash = (Get-FileHash -LiteralPath $stage3RuntimeRecoveryAuthorizationPath -Algorithm SHA256).Hash.ToUpperInvariant()
            $runtimeRecovery = Get-Content -LiteralPath $stage3RuntimeRecoveryAuthorizationPath -Raw | ConvertFrom-Json
            if ($runtimeRecoveryHash -ne $expectedStage3RuntimeRecoveryAuthorizationHash -or
                $runtimeRecovery.status -ne 'APPROVED_STAGE3_TRANCHE1_RUNTIME_LIMIT_RECOVERY' -or
                $runtimeRecovery.base_stage3_tranche1_authorization_sha256 -ne '44CFDB481778CE20804735F8CEB461717CB933E1ABEDF9531D3AA2AA405AB956' -or
                $runtimeRecovery.scope -ne 'CURRENT_CANONICAL_STAGE3_TRANCHE1_ONLY' -or
                [int]$runtimeRecovery.authorized_task_count -ne 100 -or
                [int]$runtimeRecovery.authorized_batch_index -ne 3 -or
                [int]$runtimeRecovery.default_runtime_minutes -ne 720 -or
                [int]$runtimeRecovery.maximum_resume_runtime_minutes -ne 2160 -or
                [int]$MaxRuntimeMinutes -gt [int]$runtimeRecovery.maximum_resume_runtime_minutes -or
                [bool]$runtimeRecovery.runtime_safety_gate_disabled -ne $false -or
                [int]$runtimeRecovery.remote_concurrency_ceiling -ne 2 -or
                [int]$runtimeRecovery.maximum_attempts_per_task -ne 1 -or
                [bool]$runtimeRecovery.automatic_export_retry -ne $false -or
                [double]$runtimeRecovery.incremental_stage3_tranche_budget_eecu_s -ne 750.0 -or
                [double]$runtimeRecovery.effective_internal_total_budget_eecu_s -ne 15000.0 -or
                [int]$runtimeRecovery.stop_at_tranche_qc_completed -ne 100 -or
                [int]$runtimeRecovery.stop_at_historical_qc_completed -ne 208 -or
                [bool]$runtimeRecovery.automatic_next_tranche_transition -ne $false -or
                [int]$runtimeRecovery.remaining_stage3_tasks_authorized -ne 0 -or
                [bool]$runtimeRecovery.cloud_monitoring_retry_authorized -ne $false -or
                [bool]$runtimeRecovery.frozen_manifest_mutation_forbidden -ne $true -or
                [bool]$runtimeRecovery.scientific_graph_mutation_forbidden -ne $true) {
                throw 'Stage 3 runtime-limit recovery authorization contract failed.'
            }
            $env:URBANCOOL_RUNTIME_RECOVERY_AUTHORIZATION_SHA256 = $runtimeRecoveryHash
            $env:URBANCOOL_RUNTIME_RECOVERY_SESSION_TOKEN = $token
        }
        $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
        if ($manifest.status -ne 'FROZEN_BEFORE_SUBMISSION' -or $manifest.tasks.Count -ne 2004 -or
            [double]$manifest.additional_budget_eecu_s -ne 4000.0 -or
            [double]$manifest.per_attempt_planning_ceiling_eecu_s -ne 10.0 -or
            [int]$manifest.maximum_attempts_per_logical_task -ne 1) {
            throw 'Frozen 2,004-task historical manifest/resource contract failed.'
        }
        $stage2 = Get-Content -LiteralPath $stage2AuthorizationPath -Raw | ConvertFrom-Json
        if ($stage2.status -ne 'APPROVED_CONDITIONAL_STAGE2' -or $stage2.authorized_task_keys.Count -ne 72 -or
            [int]$stage2.remote_concurrency -ne 2 -or [int]$stage2.maximum_attempts_per_task -ne 1 -or
            [bool]$stage2.automatic_export_retry -ne $false -or
            [double]$stage2.per_attempt_planning_ceiling_eecu_s -ne 10.0 -or
            [double]$stage2.incremental_stage2_budget_eecu_s -ne 325.0 -or
            [double]$stage2.authorized_internal_total_budget_eecu_s -ne 10000.0 -or
            [int]$stage2.stop_at_total_qc_completed -ne 108 -or
            [bool]$stage2.automatic_stage3_transition -ne $false -or
            [bool]$stage2.stage3_submission_authorized -ne $false) {
            throw 'Conditional Stage 2 authorization contract failed.'
        }
        $noncommercialAuthorizationHash = (Get-FileHash -LiteralPath $stage2NoncommercialAuthorizationPath -Algorithm SHA256).Hash.ToUpperInvariant()
        $noncommercial = Get-Content -LiteralPath $stage2NoncommercialAuthorizationPath -Raw | ConvertFrom-Json
        $initialExpected = @($stage2.authorized_task_keys | Select-Object -First 2)
        $initialActual = @($noncommercial.initial_validation_task_keys)
        if ($noncommercialAuthorizationHash -ne '70BCDBAC9D258B9B98613F6A326A676C8AAA598EDF9BA5B6C598362BF081CC45' -or
            $noncommercial.status -ne 'APPROVED_NONCOMMERCIAL_MONITORING_UNAVAILABLE_STAGE2' -or
            [double]$noncommercial.required_monthly_quota_eecu_s -ne 540000.0 -or
            $null -ne $noncommercial.current_month_usage_eecu_s -or $null -ne $noncommercial.remaining_monthly_quota_eecu_s -or
            [bool]$noncommercial.billing_must_remain_disabled -ne $true -or
            [bool]$noncommercial.visible_batch_eecu_is_total_usage -ne $false -or
            [int]$noncommercial.initial_validation_task_count -ne 2 -or
            $initialActual.Count -ne 2 -or $initialActual[0] -ne $initialExpected[0] -or $initialActual[1] -ne $initialExpected[1] -or
            [bool]$noncommercial.no_additional_submission_until_initial_tasks_reconciled_and_qc_completed -ne $true -or
            [bool]$noncommercial.stop_on_quota_http_403_429_or_restricted_mode_evidence -ne $true -or
            [bool]$noncommercial.retry_export_on_quota_signal -ne $false -or
            [int]$noncommercial.remote_concurrency_ceiling -ne 2 -or
            [int]$noncommercial.maximum_attempts_per_task -ne 1 -or
            [bool]$noncommercial.automatic_export_retry -ne $false -or
            [int]$noncommercial.stop_at_total_qc_completed -ne 108 -or
            [bool]$noncommercial.stage3_submission_authorized -ne $false) {
            throw 'Noncommercial bounded Stage 2 authorization contract failed.'
        }
        $resourceRecoveryAuthorizationHash = (Get-FileHash -LiteralPath $stage2ResourceRecoveryAuthorizationPath -Algorithm SHA256).Hash.ToUpperInvariant()
        $resourceRecovery = Get-Content -LiteralPath $stage2ResourceRecoveryAuthorizationPath -Raw | ConvertFrom-Json
        if ($resourceRecoveryAuthorizationHash -ne '78F048F83C675F598D8BD2F1405045CDA790D0D8AD743A1639A39CF2AEDE6D6C' -or
            $resourceRecovery.status -ne 'APPROVED_STAGE2_RESOURCE_RECOVERY' -or
            $resourceRecovery.base_stage2_authorization_sha256 -ne 'CAEAD871CA77BE793FFCC5384394693217D87AC6244BEBFCDCADD0D5B715813F' -or
            $resourceRecovery.base_noncommercial_authorization_sha256 -ne '70BCDBAC9D258B9B98613F6A326A676C8AAA598EDF9BA5B6C598362BF081CC45' -or
            $resourceRecovery.strict_quota_status_at_recovery -ne 'LOCKED_QUOTA_NOT_FULLY_VERIFIED' -or
            $null -ne $resourceRecovery.strict_monthly_usage_eecu_s -or $null -ne $resourceRecovery.strict_remaining_monthly_quota_eecu_s -or
            [bool]$resourceRecovery.bounded_noncommercial_authorization_reverified -ne $true -or
            [int]$resourceRecovery.quota_or_restricted_mode_error_count -ne 0 -or
            [int]$resourceRecovery.duplicate_operation_count -ne 0 -or
            [int]$resourceRecovery.ambiguous_submission_count -ne 0 -or
            [int]$resourceRecovery.failed_scientific_qc_count -ne 0 -or
            [bool]$resourceRecovery.projection_measurement_accepted -ne $true -or
            [bool]$resourceRecovery.preserve_conservative_projection_formula -ne $true -or
            [double]$resourceRecovery.effective_internal_total_budget_eecu_s -ne 15000.0 -or
            [double]$resourceRecovery.effective_incremental_stage2_budget_eecu_s -ne 500.0 -or
            [double]$resourceRecovery.effective_stage2_cumulative_ceiling_eecu_s -ne 544.7731217741966 -or
            [int]$resourceRecovery.remote_concurrency_ceiling -ne 2 -or
            [int]$resourceRecovery.maximum_attempts_per_task -ne 1 -or
            [bool]$resourceRecovery.automatic_export_retry -ne $false -or
            [double]$resourceRecovery.per_attempt_planning_ceiling_eecu_s -ne 10.0 -or
            [int]$resourceRecovery.stop_at_total_qc_completed -ne 108 -or
            [bool]$resourceRecovery.stage3_submission_authorized -ne $false) {
            throw 'Stage 2 resource recovery authorization contract failed.'
        }
        $stage3AuthorizationHash = (Get-FileHash -LiteralPath $stage3AuthorizationPath -Algorithm SHA256).Hash.ToUpperInvariant()
        $stage3Authorization = Get-Content -LiteralPath $stage3AuthorizationPath -Raw | ConvertFrom-Json
        if ($stage3AuthorizationHash -ne '72F6361BB4695D0FD7BBCD6EAF1F787CB2A9483560B5B1FA562E62598FFE4E87' -or
            $stage3Authorization.status -ne 'APPROVED_CANONICAL_STAGE3_TRANCHE2' -or
            $stage3Authorization.execution_architecture -ne 'CANONICAL_ONE_LOGICAL_TASK_PER_PHYSICAL_EXPORT' -or
            [bool]$stage3Authorization.grouped_export_production_forbidden -ne $true -or
            $stage3Authorization.authorized_task_keys.Count -ne 300 -or
            @($stage3Authorization.authorized_batch_indices).Count -ne 3 -or
            [int]$stage3Authorization.authorized_batch_indices[0] -ne 4 -or
            [int]$stage3Authorization.authorized_batch_indices[1] -ne 5 -or
            [int]$stage3Authorization.authorized_batch_indices[2] -ne 6 -or
            [int]$stage3Authorization.remote_concurrency_ceiling -ne 2 -or
            [int]$stage3Authorization.maximum_attempts_per_task -ne 1 -or
            [bool]$stage3Authorization.automatic_export_retry -ne $false -or
            [double]$stage3Authorization.per_attempt_planning_ceiling_eecu_s -ne 10.0 -or
            [double]$stage3Authorization.incremental_stage3_tranche_budget_eecu_s -ne 2100.0 -or
            [double]$stage3Authorization.stage3_tranche_historical_cumulative_ceiling_eecu_s -ne 2385.9745201468468 -or
            [double]$stage3Authorization.effective_internal_total_budget_eecu_s -ne 15000.0 -or
            [int]$stage3Authorization.stop_at_historical_qc_completed -ne 508 -or
            [int]$stage3Authorization.maximum_runtime_minutes -ne 6480 -or
            [int]$MaxRuntimeMinutes -gt [int]$stage3Authorization.maximum_runtime_minutes -or
            [bool]$stage3Authorization.runtime_safety_gate_disabled -ne $false -or
            [bool]$stage3Authorization.automatic_next_tranche_transition -ne $false -or
            [int]$stage3Authorization.remaining_stage3_tasks_authorized -ne 0) {
            throw 'Canonical Stage 3 tranche-2 authorization contract failed.'
        }
        $stage3Tranche2RecoveryHash = (Get-FileHash -LiteralPath $stage3Tranche2ResourceRecoveryAuthorizationPath -Algorithm SHA256).Hash.ToUpperInvariant()
        $stage3Tranche2Recovery = Get-Content -LiteralPath $stage3Tranche2ResourceRecoveryAuthorizationPath -Raw | ConvertFrom-Json
        if ($stage3Tranche2RecoveryHash -ne $expectedStage3Tranche2ResourceRecoveryAuthorizationHash -or
            $stage3Tranche2Recovery.status -ne 'APPROVED_STAGE3_TRANCHE2_RESOURCE_ENVELOPE_RECOVERY' -or
            $stage3Tranche2Recovery.scope -ne 'CURRENT_CANONICAL_STAGE3_TRANCHE2_ONLY' -or
            $stage3Tranche2Recovery.base_stage3_tranche2_authorization_sha256 -ne $stage3AuthorizationHash -or
            $stage3Tranche2Recovery.authorized_task_keys_sha256 -ne $stage3Authorization.authorized_task_keys_sha256 -or
            [int]$stage3Tranche2Recovery.authorized_task_count -ne 300 -or
            [int]$stage3Tranche2Recovery.checkpoint_tranche_qc_completed -ne 30 -or
            [Math]::Abs([double]$stage3Tranche2Recovery.checkpoint_tranche_terminal_eecu_s - 52.53016009926796) -gt 1e-9 -or
            [double]$stage3Tranche2Recovery.effective_internal_total_budget_eecu_s -ne 22000.0 -or
            [double]$stage3Tranche2Recovery.effective_incremental_stage3_tranche_budget_eecu_s -ne 3500.0 -or
            [Math]::Abs([double]$stage3Tranche2Recovery.effective_stage3_tranche_historical_cumulative_ceiling_eecu_s - 3785.9745201468468) -gt 1e-9 -or
            [double]$stage3Tranche2Recovery.effective_per_attempt_planning_reserve_eecu_s -ne 15.0 -or
            [bool]$stage3Tranche2Recovery.planning_reserve_is_hard_attempt_limit -ne $false -or
            [bool]$stage3Tranche2Recovery.actual_terminal_eecu_remains_fully_accounted -ne $true -or
            [bool]$stage3Tranche2Recovery.conservative_projection_formula_unchanged -ne $true -or
            [int]$stage3Tranche2Recovery.remote_concurrency_ceiling -ne 2 -or
            [int]$stage3Tranche2Recovery.maximum_attempts_per_task -ne 1 -or
            [bool]$stage3Tranche2Recovery.automatic_export_retry -ne $false -or
            [int]$stage3Tranche2Recovery.stop_at_tranche_qc_completed -ne 300 -or
            [int]$stage3Tranche2Recovery.stop_at_historical_qc_completed -ne 508 -or
            [bool]$stage3Tranche2Recovery.automatic_next_tranche_transition -ne $false -or
            [int]$stage3Tranche2Recovery.remaining_stage3_tasks_authorized -ne 0 -or
            [bool]$stage3Tranche2Recovery.billing_must_remain_disabled -ne $true -or
            [bool]$stage3Tranche2Recovery.runtime_safety_gate_disabled -ne $false) {
            throw 'Stage 3 tranche-2 resource recovery overlay contract failed.'
        }
        $preservedDeadline = ([datetime]::Parse([string]$stage3Tranche2Recovery.preserve_original_runtime_deadline_utc)).ToUniversalTime()
        $remainingMinutes = [Math]::Floor(($preservedDeadline - (Get-Date).ToUniversalTime()).TotalMinutes)
        if ($remainingMinutes -lt 1) { throw 'The approved Stage 3 tranche-2 runtime deadline has expired.' }
        $MaxRuntimeMinutes = [Math]::Min([int]$MaxRuntimeMinutes, [int]$remainingMinutes)
        $runtimeDeadline = $preservedDeadline.ToString('o')
        $env:URBANCOOL_STAGE3_TRANCHE2_RESOURCE_RECOVERY_AUTHORIZATION_SHA256 = $stage3Tranche2RecoveryHash
        [ordered]@{
            mutex_name=$mutexName; token=$token; wrapper_pid=$PID
            acquired_at_utc=(Get-Date).ToUniversalTime().ToString('o')
            runtime_started_at_utc=$started; runtime_deadline_utc=$runtimeDeadline
            max_runtime_minutes=$MaxRuntimeMinutes; poll_seconds=$PollSeconds
            abandoned_mutex_recovered=$abandonedRecovered; invocation=$MyInvocation.Line
            stage3_tranche2_resource_recovery_authorization_sha256=$stage3Tranche2RecoveryHash
        } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $ownerPath -Encoding UTF8
        $quota = Get-Content -LiteralPath $stage3QuotaVerificationPath -Raw | ConvertFrom-Json
        $quotaRefresh = Get-Content -LiteralPath $stage3QuotaRefreshPath -Raw | ConvertFrom-Json
        $quotaRefreshAgeSeconds = ((Get-Date).ToUniversalTime() - ([datetime]::Parse([string]$quotaRefresh.checked_at_utc)).ToUniversalTime()).TotalSeconds
        if ($quotaRefresh.status -ne 'PASS_STAGE3_NONCOMMERCIAL_RUNTIME_REFRESH' -or
            $quotaRefresh.project -ne 'urbancool-ai-huit-2026' -or
            $quotaRefresh.authorization_scope -ne 'STAGE3_TRANCHE2' -or
            $quotaRefresh.stage3_authorization_sha256 -ne '72F6361BB4695D0FD7BBCD6EAF1F787CB2A9483560B5B1FA562E62598FFE4E87' -or
            $quotaRefresh.base_quota_evidence_sha256 -ne '001D6987C78F121CA965F5E9173C618F079666AD5EF7F3D059EF42A6CD79D56D' -or
            $quotaRefresh.registration_state -ne 'REGISTERED_NOT_COMMERCIALLY' -or
            [double]$quotaRefresh.effective_monthly_quota_eecu_s -ne 540000.0 -or
            $null -ne $quotaRefresh.strict_current_month_usage_eecu_s -or
            $null -ne $quotaRefresh.strict_remaining_monthly_quota_eecu_s -or
            [bool]$quotaRefresh.cloud_monitoring_query_performed -ne $false -or
            [int]$quotaRefresh.quota_or_restricted_mode_failure_count -ne 0 -or
            [int]$quotaRefresh.hidden_operation_count -ne 0 -or
            [int]$quotaRefresh.duplicate_operation_count -ne 0 -or
            [int]$quotaRefresh.ambiguous_operation_count -ne 0 -or
            [bool]$quotaRefresh.all_active_operations_known -ne $true -or
            [int]$quotaRefresh.active_or_queued_operation_count -gt 2 -or
            $quotaRefreshAgeSeconds -lt -5 -or $quotaRefreshAgeSeconds -gt 86400) {
            throw 'Stage 3 noncommercial runtime quota refresh is missing, stale, or failed. No Earth Engine task may be submitted.'
        }
        $strictQuotaPass = ($quota.status -eq 'PASS_QUOTA_VERIFIED' -and [bool]$quota.quota_gate_pass -eq $true -and
            [bool]$quota.registration_pass -eq $true -and [bool]$quota.monthly_headroom_pass -eq $true -and
            [bool]$quota.quota_api_pass -eq $true -and [double]$quota.required_incremental_budget_eecu_s -eq 750.0)
        $bounded = $quota.noncommercial_bounded_authorization_evidence
        $communityBoundedPass = ($quota.status -eq 'LOCKED_QUOTA_NOT_FULLY_VERIFIED' -and [bool]$quota.quota_gate_pass -eq $false -and
            $quota.project_config.registrationState -eq 'REGISTERED_NOT_COMMERCIALLY' -and
            [bool]$quota.registration_pass -eq $true -and [double]$quota.effective_monthly_quota_eecu_s -eq 540000.0 -and
            [bool]$quota.quota_api_pass -eq $true -and
            $quota.project_specific_concurrency_status -eq 'PROJECT_SPECIFIC_CONCURRENCY_UNKNOWN' -and
            $bounded.status -eq 'ELIGIBLE_NONCOMMERCIAL_MONITORING_UNAVAILABLE' -and [bool]$bounded.gate_pass -eq $true -and
            [bool]$bounded.monitoring_usage_unknown -eq $true -and
            [bool]$bounded.monitoring_unavailable_because_billing -eq $true -and
            [bool]$bounded.visible_batch_eecu_is_lower_bound_only -eq $true -and
            [bool]$bounded.daily_cap_allows_bounded_stage2 -eq $true -and
            [bool]$bounded.quota_exhaustion_evidence_detected -eq $false -and
            [int]$bounded.documented_scheduling_reference -eq 2 -and
            $quota.authorization_scope -eq 'STAGE3_TRANCHE1' -and [double]$stage3Authorization.incremental_stage3_tranche_budget_eecu_s -eq 2100.0)
        if (-not ($strictQuotaPass -or $communityBoundedPass)) {
            throw "Stage 3 quota contract is neither strict PASS nor authorized noncommercial-monitoring-unavailable. No Earth Engine task may be submitted. Evidence: $stage3QuotaVerificationPath"
        }
        $env:URBANCOOL_RUNTIME_RECOVERY_AUTHORIZATION_SHA256 = $stage3AuthorizationHash
        $env:URBANCOOL_RUNTIME_RECOVERY_SESSION_TOKEN = $token
        $stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
        $logPath = Join-Path $logRoot "runner_$stamp.log"
        $storageWatcherStdout = Join-Path $logRoot "storage_watchdog_$stamp.stdout.log"
        $storageWatcherStderr = Join-Path $logRoot "storage_watchdog_$stamp.stderr.log"
        $env:URBANCOOL_STORAGE_WATCHDOG_REQUIRED = '1'
        $env:URBANCOOL_STORAGE_WATCHDOG_OWNER_PID = [string]$PID
        if ($MaxRuntimeMinutes -gt 720) {
            [ordered]@{
                status='STARTED'; token=$token; wrapper_pid=$PID
                started_at_utc=$started; deadline_utc=$runtimeDeadline
                max_runtime_minutes=$MaxRuntimeMinutes
                authorization_sha256=$env:URBANCOOL_RUNTIME_RECOVERY_AUTHORIZATION_SHA256
                base_stage3_authorization_sha256=$stage3AuthorizationHash
                tranche_scope=300; next_tranche_locked=$true
                continuation_authorization_sha256=$null
                resource_recovery_authorization_sha256=$stage3Tranche2RecoveryHash
            } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $runtimeSessionPath -Encoding UTF8
        }
        $storageWatcherProcess = Start-Process -FilePath 'powershell.exe' -ArgumentList @(
            '-NoProfile','-ExecutionPolicy','Bypass','-File',$storageWatcherScript,
            '-OwnerPid',[string]$PID,'-IntervalSeconds','20'
        ) -WindowStyle Hidden -RedirectStandardOutput $storageWatcherStdout -RedirectStandardError $storageWatcherStderr -PassThru
        Push-Location $projectRoot
        try {
            while ($true) {
                $state = if (Test-Path -LiteralPath $statePath) { Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json } else { $null }
                if ($state -and ($state.status -eq 'CANONICAL_STAGE3_TRANCHE2_COMPLETE_AWAITING_APPROVAL' -or $state.stage_gates.'3' -eq 'TRANCHE2_PASS_AWAITING_APPROVAL')) {
                    $exitCode = 0; $reason = 'CANONICAL_STAGE3_TRANCHE2_COMPLETE_AWAITING_APPROVAL'
                    break
                }
                $action = 'run-stage3'
                $savedPreference = $ErrorActionPreference
                try {
                    $ErrorActionPreference = 'Continue'
                    & $python $runner $action --max-runtime-minutes $MaxRuntimeMinutes --poll-seconds $PollSeconds 2>&1 |
                        Tee-Object -FilePath $logPath -Append
                    $nativeExit = $LASTEXITCODE
                } finally { $ErrorActionPreference = $savedPreference }
                if ($nativeExit -ne 0) { $exitCode = $nativeExit; $reason = "NATIVE_PROCESS_FAILURE_$action"; break }
                $state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
                if ($state.status -eq 'CANONICAL_STAGE3_TRANCHE2_COMPLETE_AWAITING_APPROVAL' -or $state.stage_gates.'3' -eq 'TRANCHE2_PASS_AWAITING_APPROVAL') {
                    $exitCode = 0; $reason = 'CANONICAL_STAGE3_TRANCHE2_COMPLETE_AWAITING_APPROVAL'
                    break
                }
                $exitCode = 0; $reason = [string]$state.status; break
            }
        } finally { Pop-Location }
    }
} catch {
    $exitCode = 1; $reason = 'WRAPPER_EXCEPTION'; $failure = $_.Exception.ToString()
    [Console]::Error.WriteLine($failure)
} finally {
    if ($null -ne $storageWatcherProcess) {
        try {
            if (-not $storageWatcherProcess.HasExited) { Stop-Process -Id $storageWatcherProcess.Id -Force -ErrorAction SilentlyContinue }
        } catch { [Console]::Error.WriteLine("Storage watcher cleanup failed: $($_.Exception)") }
    }
    try { if ($hasMutex) { $mutex.ReleaseMutex(); $released = $true } }
    catch { [Console]::Error.WriteLine("Mutex release failed: $($_.Exception)") }
    finally { $mutex.Dispose() }
    if ($released -and (Test-Path -LiteralPath $ownerPath)) {
        try { $owner = Get-Content -LiteralPath $ownerPath -Raw | ConvertFrom-Json; if ($owner.token -eq $token) { Remove-Item -LiteralPath $ownerPath -Force } } catch {}
    }
    if ($MaxRuntimeMinutes -gt 720 -and (Test-Path -LiteralPath $runtimeSessionPath -PathType Leaf)) {
        try {
            $runtimeSession = Get-Content -LiteralPath $runtimeSessionPath -Raw | ConvertFrom-Json
            if ($runtimeSession.token -eq $token) {
                $runtimeSession.status = 'CONSUMED'
                $runtimeSession | Add-Member -NotePropertyName ended_at_utc -NotePropertyValue ((Get-Date).ToUniversalTime().ToString('o')) -Force
                $runtimeSession | Add-Member -NotePropertyName exit_code -NotePropertyValue $exitCode -Force
                $runtimeSession | Add-Member -NotePropertyName exit_reason -NotePropertyValue $reason -Force
                $runtimeSession | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $runtimeSessionPath -Encoding UTF8
            }
        } catch { [Console]::Error.WriteLine("Runtime recovery session finalization failed: $($_.Exception)") }
    }
    New-Item -ItemType Directory -Path $logRoot -Force | Out-Null
    $exitPath = Join-Path $logRoot ("runner_" + (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssfffZ') + ".exit.json")
    [ordered]@{
        script='start_phase18_historical_full_runner.ps1'; wrapper_pid=$PID
        started_at_utc=$started; ended_at_utc=(Get-Date).ToUniversalTime().ToString('o')
        exit_code=$exitCode; exit_reason=$reason; failure_detail=$failure; log_path=$logPath
        max_runtime_minutes=$MaxRuntimeMinutes; poll_seconds=$PollSeconds
        runtime_root=$env:URBANCOOL_RUNTIME_ROOT; temp_path=$env:TEMP; cache_path=$env:XDG_CACHE_HOME
        storage_watcher_pid=if($null -ne $storageWatcherProcess){$storageWatcherProcess.Id}else{$null}
        storage_watcher_stdout=$storageWatcherStdout; storage_watcher_stderr=$storageWatcherStderr
        mutex_name=$mutexName; mutex_acquired=$hasMutex; abandoned_mutex_recovered=$abandonedRecovered
        mutex_released=$released; budget_reset=$false
    } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $exitPath -Encoding UTF8
    Write-Host "Historical runner exited with code $exitCode and reason $reason. Exit record: $exitPath"
}
exit $exitCode
