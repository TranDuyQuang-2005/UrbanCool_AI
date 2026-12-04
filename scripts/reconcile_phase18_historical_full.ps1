[CmdletBinding()]
param()
$ErrorActionPreference='Stop'
$root=[System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
. (Join-Path $PSScriptRoot 'set_urbancool_e_drive_env.ps1') -ProjectRoot $root
$python=Join-Path $root '.venv\Scripts\python.exe'
$runner=Join-Path $root 'scripts\run_phase18_historical_full.py'
Push-Location $root
try { & $python $runner reconcile; exit $LASTEXITCODE }
finally { Pop-Location }
