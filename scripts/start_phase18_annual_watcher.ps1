[CmdletBinding()]
param(
    [ValidateRange(10, 300)]
    [int]$PollSeconds = 30,
    [switch]$MutexProbeOnly,
    [ValidateRange(0, 30)]
    [int]$MutexProbeHoldSeconds = 0,
    [switch]$MutexProbeThrowAfterAcquire
)

$ErrorActionPreference = 'Stop'
$projectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
$watcher = Join-Path $projectRoot 'scripts\complete_phase18_annual_audit.py'
$reportRoot = Join-Path $projectRoot 'reports\phase18_annual'
$exportsRoot = Join-Path $projectRoot 'exports'
$lockPath = Join-Path $exportsRoot '.phase18_annual_audit_orchestrator.lock'
$archiveRoot = Join-Path $exportsRoot 'recovery_archive'
$logRoot = Join-Path $reportRoot 'runtime_logs'
$mutexName = 'Local\UrbanCool_Phase18_Annual_Watcher'
$mutexOwnerPath = Join-Path $logRoot 'watcher_mutex_owner.json'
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
        $hasMutex = $true
        $mutexAbandonedRecovered = $true
    }
    if (-not $hasMutex) {
        $ownerDescription = Get-MutexOwnerDescription $mutexOwnerPath
        throw "Another Phase 18 Annual watcher wrapper owns the execution mutex ($mutexName): $ownerDescription"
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
        throw 'Intentional watcher mutex lifecycle regression probe exception.'
    }
    if ($MutexProbeOnly) {
        if ($MutexProbeHoldSeconds -gt 0) { Start-Sleep -Seconds $MutexProbeHoldSeconds }
        $exitCode = 0
        $exitReason = 'MUTEX_PROBE_COMPLETE'
    }
    else {
    $live = Get-Phase18PythonProcess 'complete_phase18_annual_audit.py'
    if ($live.Count -gt 0) {
        $details = ($live | ForEach-Object { "PID=$($_.ProcessId) $($_.CommandLine)" }) -join [Environment]::NewLine
        throw "A Phase 18 Annual watcher is already active:$([Environment]::NewLine)$details"
    }
    foreach ($required in @($python, $watcher)) {
        if (-not (Test-Path -LiteralPath $required -PathType Leaf)) { throw "Required file missing: $required" }
    }

    if (Test-Path -LiteralPath $lockPath) {
        $lockText = Get-Content -LiteralPath $lockPath -Raw
        $match = [regex]::Match($lockText, '\bpid=(\d+)\b')
        if ($match.Success) {
            $ownerPid = [int]$match.Groups[1].Value
            $owner = Get-CimInstance Win32_Process -Filter "ProcessId = $ownerPid" -ErrorAction SilentlyContinue
            if ($owner -and $owner.CommandLine -match 'complete_phase18_annual_audit\.py') {
                throw "Watcher lock is owned by live PID $ownerPid."
            }
        }
        New-Item -ItemType Directory -Path $archiveRoot -Force | Out-Null
        $staleTarget = Join-Path $archiveRoot (".phase18_annual_audit_orchestrator.lock.stale." + (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ'))
        Move-Item -LiteralPath $lockPath -Destination $staleTarget
        Write-Host "Archived stale watcher lock to $staleTarget"
    }

    $stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
    $logPath = Join-Path $logRoot "watcher_$stamp.log"
    $exitPath = Join-Path $logRoot "watcher_$stamp.exit.json"
    Write-Host "Phase 18 Annual watcher starting in this standalone terminal."
    Write-Host "Log: $logPath"
    Push-Location $projectRoot
    try {
        # Windows PowerShell 5.1 wraps native stderr as ErrorRecord objects.
        # Preserve stderr in the log and use the native exit code as authority.
        $wrapperErrorPreference = $ErrorActionPreference
        try {
            $ErrorActionPreference = 'Continue'
            & $python $watcher --poll-seconds $PollSeconds 2>&1 |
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
    $statusPath = Join-Path $reportRoot 'phase18_annual_postprocess_status.json'
    $exitReason = if (Test-Path -LiteralPath $statusPath) {
        (Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json).status
    } else { 'WATCHER_EXIT_WITHOUT_POSTPROCESS_STATUS' }
    }
}
catch {
    $exitCode = 1
    $exitReason = 'WRAPPER_EXCEPTION'
    $failureDetail = $_.Exception.ToString()
    [Console]::Error.WriteLine($failureDetail)
}
finally {
    try {
        if ($hasMutex) {
            $mutex.ReleaseMutex()
            $mutexReleased = $true
        }
    }
    catch {
        [Console]::Error.WriteLine("Failed to release watcher mutex: $($_.Exception)")
    }
    finally {
        try { $mutex.Dispose() }
        catch { [Console]::Error.WriteLine("Failed to dispose watcher mutex: $($_.Exception)") }
    }
    if ($mutexReleased -and (Test-Path -LiteralPath $mutexOwnerPath -PathType Leaf)) {
        try {
            $owner = Get-Content -LiteralPath $mutexOwnerPath -Raw | ConvertFrom-Json
            if ($owner.token -eq $mutexToken) { Remove-Item -LiteralPath $mutexOwnerPath -Force }
        }
        catch {
            [Console]::Error.WriteLine("Failed to clean watcher mutex owner record: $($_.Exception)")
        }
    }
    try {
        New-Item -ItemType Directory -Path $logRoot -Force | Out-Null
        if (-not $exitPath) {
            $fallbackStamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssfffZ')
            $exitPath = Join-Path $logRoot "watcher_${fallbackStamp}_pid${PID}.exit.json"
        }
        if ($failureDetail -and $logPath) {
            Add-Content -LiteralPath $logPath -Value ("WRAPPER_EXCEPTION: " + $failureDetail) -Encoding UTF8
        }
        [ordered]@{
            script = 'start_phase18_annual_watcher.ps1'
            wrapper_pid = $PID
            started_at_utc = $started
            ended_at_utc = (Get-Date).ToUniversalTime().ToString('o')
            exit_code = $exitCode
            exit_reason = [string]$exitReason
            failure_detail = $failureDetail
            poll_seconds = $PollSeconds
            log_path = $logPath
            native_stderr_is_fatal = $false
            native_process_failed = ($exitCode -ne 0)
            mutex_name = $mutexName
            mutex_owner_record = $mutexOwnerPath
            mutex_acquired = $hasMutex
            abandoned_mutex_recovered = $mutexAbandonedRecovered
            mutex_released = $mutexReleased
            mutex_probe_only = [bool]$MutexProbeOnly
            complete_package_requires_520_qc = $true
        } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $exitPath -Encoding UTF8
        Write-Host "Watcher exited with code $exitCode and reason $exitReason. Exit record: $exitPath"
    }
    catch {
        [Console]::Error.WriteLine("Failed to persist watcher exit record: $($_.Exception)")
    }
}

exit $exitCode
