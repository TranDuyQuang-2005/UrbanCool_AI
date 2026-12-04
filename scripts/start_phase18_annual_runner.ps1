[CmdletBinding()]
param(
    [ValidateRange(1, 720)]
    [int]$MaxRuntimeMinutes = 720,
    [ValidateRange(10, 300)]
    [int]$PollSeconds = 15,
    [switch]$MutexProbeOnly,
    [ValidateRange(0, 30)]
    [int]$MutexProbeHoldSeconds = 0,
    [switch]$MutexProbeThrowAfterAcquire
)

$ErrorActionPreference = 'Stop'
$projectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
$runner = Join-Path $projectRoot 'scripts\run_phase18_annual.py'
$reportRoot = Join-Path $projectRoot 'reports\phase18_annual'
$manifestPath = Join-Path $reportRoot 'full_city_2025_execution_manifest.json'
$registryPath = Join-Path $reportRoot 'full_city_2025_task_registry.json'
$policyPath = Join-Path $reportRoot 'annual_resource_policy.json'
$masterPath = Join-Path $projectRoot 'data\full_city\master\grid_month_features.parquet'
$logRoot = Join-Path $reportRoot 'runtime_logs'
$expectedMaster = '4F2550F96DCB9984B3F2AD9C467465FA67CFAF769C259C07AB8EAC1D88FF0BC4'
$mutexName = 'Local\UrbanCool_Phase18_Annual_Runner'
$mutexOwnerPath = Join-Path $logRoot 'runner_mutex_owner.json'
$mutexToken = [guid]::NewGuid().ToString('N')
$mutex = New-Object System.Threading.Mutex($false, $mutexName)
$hasMutex = $false
$mutexAbandonedRecovered = $false
$mutexReleased = $false
$exitCode = 1
$exitReason = 'STARTUP_FAILURE'
$failureDetail = $null
$logPath = $null
$exitPath = $null
$started = (Get-Date).ToUniversalTime().ToString('o')
$statePath = Join-Path $reportRoot 'full_city_2025_execution_state.json'

function Get-Phase18PythonProcess([string]$ScriptName) {
    @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $_.Name -match '^python(w)?\.exe$' -and $_.CommandLine -match [regex]::Escape($ScriptName)
    })
}

function Get-MutexOwnerDescription([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return 'owner record is absent; the named mutex is still authoritative'
    }
    try {
        $record = Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json
        $process = Get-CimInstance Win32_Process -Filter "ProcessId = $($record.wrapper_pid)" -ErrorAction SilentlyContinue
        if ($process) {
            return "live wrapper PID=$($record.wrapper_pid), started=$($record.acquired_at_utc), command=$($process.CommandLine)"
        }
        return "stale owner record PID=$($record.wrapper_pid), acquired=$($record.acquired_at_utc); mutex remains owned by another live handle"
    }
    catch {
        return "owner record could not be parsed: $($_.Exception.Message)"
    }
}

try {
    try {
        $hasMutex = $mutex.WaitOne(0)
    }
    catch [System.Threading.AbandonedMutexException] {
        # WaitOne transfers ownership to this thread when the previous owner
        # terminated without releasing.  Treat that as a recoverable acquire,
        # but record it explicitly for the audit trail.
        $hasMutex = $true
        $mutexAbandonedRecovered = $true
    }
    if (-not $hasMutex) {
        $ownerDescription = Get-MutexOwnerDescription $mutexOwnerPath
        throw "Another Phase 18 Annual runner wrapper owns the execution mutex ($mutexName): $ownerDescription"
    }
    New-Item -ItemType Directory -Path $logRoot -Force | Out-Null
    [ordered]@{
        mutex_name = $mutexName
        token = $mutexToken
        wrapper_pid = $PID
        acquired_at_utc = (Get-Date).ToUniversalTime().ToString('o')
        abandoned_mutex_recovered = $mutexAbandonedRecovered
        script = $MyInvocation.MyCommand.Path
        invocation = $MyInvocation.Line
        host = $env:COMPUTERNAME
    } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $mutexOwnerPath -Encoding UTF8

    if ($MutexProbeThrowAfterAcquire) {
        throw 'Intentional mutex lifecycle regression probe exception.'
    }
    if ($MutexProbeOnly) {
        if ($MutexProbeHoldSeconds -gt 0) { Start-Sleep -Seconds $MutexProbeHoldSeconds }
        $exitCode = 0
        $exitReason = 'MUTEX_PROBE_COMPLETE'
    }
    else {
    $live = Get-Phase18PythonProcess 'run_phase18_annual.py'
    if ($live.Count -gt 0) {
        $details = ($live | ForEach-Object { "PID=$($_.ProcessId) $($_.CommandLine)" }) -join [Environment]::NewLine
        throw "A Phase 18 Annual runner is already active:$([Environment]::NewLine)$details"
    }
    foreach ($required in @($python, $runner, $manifestPath, $registryPath, $policyPath, $masterPath)) {
        if (-not (Test-Path -LiteralPath $required -PathType Leaf)) { throw "Required file missing: $required" }
    }

    $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
    $registry = Get-Content -LiteralPath $registryPath -Raw | ConvertFrom-Json
    $policy = Get-Content -LiteralPath $policyPath -Raw | ConvertFrom-Json
    if ($manifest.status -ne 'FROZEN_BEFORE_SUBMISSION' -or $manifest.tasks.Count -ne 520) {
        throw 'Frozen 520-task manifest contract failed.'
    }
    if ($registry.tasks.Count -ne 520) { throw 'Registry does not contain exactly 520 logical tasks.' }
    if ($policy.status -ne 'APPROVED_AND_FROZEN' -or
        [double]$policy.total_additional_budget_eecu_s -ne 1500.0 -or
        [double]$policy.per_attempt_eecu_warning_s -ne 5.0 -or
        [double]$policy.per_attempt_eecu_stop_submission_s -ne 10.0 -or
        [int]$policy.maximum_concurrency -ne 3 -or
        [int]$policy.maximum_attempts_per_logical_task -ne 3) {
        throw 'Frozen resource policy contract failed.'
    }
    $actualMaster = (Get-FileHash -LiteralPath $masterPath -Algorithm SHA256).Hash.ToUpperInvariant()
    if ($actualMaster -ne $expectedMaster) { throw "Master checksum mismatch: $actualMaster" }

    New-Item -ItemType Directory -Path $logRoot -Force | Out-Null
    $stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
    $logPath = Join-Path $logRoot "runner_$stamp.log"
    $exitPath = Join-Path $logRoot "runner_$stamp.exit.json"
    Write-Host "Phase 18 Annual runner starting in this standalone terminal."
    Write-Host "Log: $logPath"
    Write-Host "Command: $python $runner annual --max-runtime-minutes $MaxRuntimeMinutes --poll-seconds $PollSeconds"
    Push-Location $projectRoot
    try {
        # Windows PowerShell 5.1 converts native stderr into ErrorRecord objects.
        # Keep wrapper validation terminating, but do not let a native stderr line
        # terminate this pipeline before the traceback and real exit code are saved.
        $wrapperErrorPreference = $ErrorActionPreference
        try {
            $ErrorActionPreference = 'Continue'
            & $python $runner annual --max-runtime-minutes $MaxRuntimeMinutes --poll-seconds $PollSeconds 2>&1 |
                Tee-Object -FilePath $logPath
            $exitCode = $LASTEXITCODE
        }
        finally {
            $ErrorActionPreference = $wrapperErrorPreference
        }
    }
    finally {
        Pop-Location
    }
    $stateStatus = if (Test-Path -LiteralPath $statePath) {
        (Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json).status
    } else { 'MISSING_STATE' }
    $exitReason = if ($exitCode -eq 0) {
        [string]$stateStatus
    } else {
        "NATIVE_PROCESS_FAILURE_WITH_STATE_$stateStatus"
    }
    }
}
catch {
    $exitCode = 1
    $exitReason = 'WRAPPER_EXCEPTION'
    $failureDetail = $_.Exception.ToString()
    [Console]::Error.WriteLine($failureDetail)
}
finally {
    # Release/dispose before writing the final record so a failing audit write
    # can never strand a live mutex.  If the host is killed, Windows marks the
    # mutex abandoned and the next wrapper recovers it in the catch above.
    try {
        if ($hasMutex) {
            $mutex.ReleaseMutex()
            $mutexReleased = $true
        }
    }
    catch {
        [Console]::Error.WriteLine("Failed to release runner mutex: $($_.Exception)")
    }
    finally {
        try { $mutex.Dispose() }
        catch { [Console]::Error.WriteLine("Failed to dispose runner mutex: $($_.Exception)") }
    }
    if ($mutexReleased -and (Test-Path -LiteralPath $mutexOwnerPath -PathType Leaf)) {
        try {
            $owner = Get-Content -LiteralPath $mutexOwnerPath -Raw | ConvertFrom-Json
            if ($owner.token -eq $mutexToken) { Remove-Item -LiteralPath $mutexOwnerPath -Force }
        }
        catch {
            [Console]::Error.WriteLine("Failed to clean runner mutex owner record: $($_.Exception)")
        }
    }
    try {
        New-Item -ItemType Directory -Path $logRoot -Force | Out-Null
        if (-not $exitPath) {
            $fallbackStamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssfffZ')
            $exitPath = Join-Path $logRoot "runner_${fallbackStamp}_pid${PID}.exit.json"
        }
        if ($failureDetail -and $logPath) {
            Add-Content -LiteralPath $logPath -Value ("WRAPPER_EXCEPTION: " + $failureDetail) -Encoding UTF8
        }
        [ordered]@{
            script = 'start_phase18_annual_runner.ps1'
            wrapper_pid = $PID
            started_at_utc = $started
            ended_at_utc = (Get-Date).ToUniversalTime().ToString('o')
            exit_code = $exitCode
            exit_reason = $exitReason
            failure_detail = $failureDetail
            max_runtime_minutes = $MaxRuntimeMinutes
            poll_seconds = $PollSeconds
            state_path = $statePath
            log_path = $logPath
            native_stderr_is_fatal = $false
            native_process_failed = ($exitCode -ne 0)
            mutex_name = $mutexName
            mutex_owner_record = $mutexOwnerPath
            mutex_acquired = $hasMutex
            abandoned_mutex_recovered = $mutexAbandonedRecovered
            mutex_released = $mutexReleased
            mutex_probe_only = [bool]$MutexProbeOnly
            budget_reset = $false
        } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $exitPath -Encoding UTF8
        Write-Host "Runner exited with code $exitCode and reason $exitReason. Exit record: $exitPath"
    }
    catch {
        [Console]::Error.WriteLine("Failed to persist runner exit record: $($_.Exception)")
    }
}

exit $exitCode
