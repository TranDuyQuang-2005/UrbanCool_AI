[CmdletBinding()]
param([string]$ProjectRoot = (Split-Path -Parent $PSScriptRoot))

$ErrorActionPreference = 'Stop'
$ProjectRoot = [System.IO.Path]::GetFullPath($ProjectRoot)
if ([System.IO.Path]::GetPathRoot($ProjectRoot) -ne 'E:\') {
    throw "UrbanCool AI controlled runtime storage must remain on E:. Root=$ProjectRoot"
}

$runtimeRoot = Join-Path $ProjectRoot '.runtime\phase18_historical_full'
$runtimeTemp = Join-Path $runtimeRoot 'temp'
$runtimeCache = Join-Path $runtimeRoot 'cache'
$runtimePyCache = Join-Path $runtimeRoot 'pycache'

$paths = [ordered]@{
    TEMP=$runtimeTemp; TMP=$runtimeTemp; TMPDIR=$runtimeTemp
    ARROW_TMPDIR=$runtimeTemp; JOBLIB_TEMP_FOLDER=$runtimeTemp
    DASK_TEMPORARY_DIRECTORY=(Join-Path $runtimeTemp 'dask')
    RAY_TMPDIR=(Join-Path $runtimeTemp 'ray')
    POLARS_TEMP_DIR=(Join-Path $runtimeTemp 'polars')
    CPL_TMPDIR=(Join-Path $runtimeTemp 'gdal')
    SQLITE_TMPDIR=(Join-Path $runtimeTemp 'sqlite')
    PIP_CACHE_DIR=(Join-Path $runtimeCache 'pip')
    NPM_CONFIG_CACHE=(Join-Path $runtimeCache 'npm')
    YARN_CACHE_FOLDER=(Join-Path $runtimeCache 'yarn')
    PNPM_HOME=(Join-Path $runtimeCache 'pnpm')
    COREPACK_HOME=(Join-Path $runtimeCache 'corepack')
    MPLCONFIGDIR=(Join-Path $runtimeCache 'matplotlib')
    NUMBA_CACHE_DIR=(Join-Path $runtimeCache 'numba')
    XDG_CACHE_HOME=(Join-Path $runtimeCache 'xdg')
    PYTHONPYCACHEPREFIX=$runtimePyCache
    HF_HOME=(Join-Path $runtimeCache 'huggingface')
    HUGGINGFACE_HUB_CACHE=(Join-Path $runtimeCache 'huggingface\hub')
    TRANSFORMERS_CACHE=(Join-Path $runtimeCache 'huggingface\transformers')
    TORCH_HOME=(Join-Path $runtimeCache 'torch')
    CUDA_CACHE_PATH=(Join-Path $runtimeCache 'cuda')
    KERAS_HOME=(Join-Path $runtimeCache 'keras')
    UV_CACHE_DIR=(Join-Path $runtimeCache 'uv')
    POETRY_CACHE_DIR=(Join-Path $runtimeCache 'poetry')
    PLAYWRIGHT_BROWSERS_PATH=(Join-Path $runtimeCache 'playwright')
    WANDB_DIR=(Join-Path $runtimeCache 'wandb')
}

foreach ($path in @($runtimeRoot,$runtimeTemp,$runtimeCache,$runtimePyCache) + @($paths.Values)) {
    New-Item -ItemType Directory -Path $path -Force | Out-Null
}
foreach ($entry in $paths.GetEnumerator()) {
    [Environment]::SetEnvironmentVariable($entry.Key,[string]$entry.Value,'Process')
}

# Child processes inherit these values. Do not change Windows user/machine
# TEMP, the pagefile, credentials, or any data outside the project runtime.
$env:URBANCOOL_RUNTIME_ROOT = $runtimeRoot
$env:URBANCOOL_STORAGE_POLICY = 'E_DRIVE_FIRST'

