[CmdletBinding()]
param(
    [ValidateRange(5, 300)]
    [int]$IntervalSeconds = 15,
    [switch]$Once
)

$ErrorActionPreference = 'Stop'
$projectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$reportRoot = Join-Path $projectRoot 'reports\phase18_annual'
$statePath = Join-Path $reportRoot 'full_city_2025_execution_state.json'
$registryPath = Join-Path $reportRoot 'full_city_2025_task_registry.json'
$orchestratorLog = Join-Path $projectRoot 'exports\phase18_annual_audit_orchestrator.log'

function Get-Phase18Processes {
    @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $_.Name -match '^python(w)?\.exe$' -and
        ($_.CommandLine -match 'run_phase18_annual\.py' -or $_.CommandLine -match 'complete_phase18_annual_audit\.py')
    } | Select-Object ProcessId, ParentProcessId, CreationDate, Name, CommandLine)
}

do {
    Clear-Host
    Write-Host "Phase 18 Annual monitor - $((Get-Date).ToString('yyyy-MM-dd HH:mm:ss zzz'))"
    Write-Host ('=' * 96)
    if (Test-Path -LiteralPath $statePath) {
        $state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
        Write-Host "State: $($state.status)  Updated UTC: $($state.updated_at_utc)"
        Write-Host ("QC: {0}/520  Pending: {1}  Active attempts: {2}" -f $state.qc_completed, $state.pending, $state.active_attempts)
        Write-Host ("EECU: {0:N6}/1500  Remaining: {1:N6}  Max attempt: {2:N6}" -f $state.reported_additional_eecu_s, $state.remaining_additional_budget_eecu_s, $state.maximum_attempt_eecu_s)
        Write-Host "Resource gate: $($state.resource_gate)$($state.gate)"
    } else {
        Write-Host "Execution state missing: $statePath"
    }
    if (Test-Path -LiteralPath $registryPath) {
        $registry = Get-Content -LiteralPath $registryPath -Raw | ConvertFrom-Json
        $groups = $registry.tasks | Group-Object status | Sort-Object Name
        Write-Host 'Logical task statuses:'
        $groups | ForEach-Object { Write-Host ("  {0,-24} {1,4}" -f $_.Name, $_.Count) }
    }
    $processes = Get-Phase18Processes
    if ($processes.Count -eq 0) {
        Write-Host 'Runner/watcher processes: NONE'
    } else {
        Write-Host 'Runner/watcher processes:'
        $processes | Format-Table -AutoSize | Out-Host
    }
    if (Test-Path -LiteralPath $orchestratorLog) {
        Write-Host 'Watcher/orchestrator log tail:'
        Get-Content -LiteralPath $orchestratorLog -Tail 8 | ForEach-Object { Write-Host "  $_" }
    }
    if (-not $Once) { Start-Sleep -Seconds $IntervalSeconds }
} while (-not $Once)
