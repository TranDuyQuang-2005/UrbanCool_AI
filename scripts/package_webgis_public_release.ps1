[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$sourceRoot = Join-Path $projectRoot 'reports\phase18_parallel_development\webgis_prototype'
$reportRoot = Join-Path $projectRoot 'reports\webgis_public_release'
$releaseRoot = Join-Path $reportRoot 'repository'

$files = @(
    'index.html',
    'app.js',
    'styles.css',
    'README.md',
    'NOTICE.md',
    'vercel.json',
    'data\annual_hotspots.js',
    'data\boundary.js',
    'data\grid.js',
    'data\manifest.js',
    'data\manifest.json',
    'data\model_a.js',
    'data\provenance.js',
    'data\months\2025-01.js',
    'data\months\2025-02.js',
    'data\months\2025-03.js',
    'data\months\2025-04.js',
    'data\months\2025-05.js',
    'data\months\2025-06.js',
    'data\months\2025-07.js',
    'data\months\2025-08.js',
    'data\months\2025-09.js',
    'data\months\2025-10.js',
    'data\months\2025-11.js',
    'data\months\2025-12.js'
)

New-Item -ItemType Directory -Path $reportRoot -Force | Out-Null
New-Item -ItemType Directory -Path $releaseRoot -Force | Out-Null

foreach ($relativePath in $files) {
    $source = Join-Path $sourceRoot $relativePath
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
        throw "Missing allowlisted release file: $source"
    }
    $destination = Join-Path $releaseRoot $relativePath
    New-Item -ItemType Directory -Path (Split-Path -Parent $destination) -Force | Out-Null
    Copy-Item -LiteralPath $source -Destination $destination -Force
}

$unexpected = Get-ChildItem -LiteralPath $releaseRoot -Recurse -File |
    Where-Object { $_.FullName -notmatch '[\\/]\.(git|vercel)[\\/]' } |
    ForEach-Object { $_.FullName.Substring($releaseRoot.Length + 1) }
$unexpected = @($unexpected | Where-Object { $_ -notin $files -and $_ -notin @('.env.local', '.gitignore') })
if ($unexpected.Count -gt 0) {
    throw "Release directory contains non-allowlisted files: $($unexpected -join ', ')"
}

$totalBytes = [long]0
$entries = foreach ($relativePath in $files) {
    $file = Get-Item -LiteralPath (Join-Path $releaseRoot $relativePath)
    $totalBytes += $file.Length
    [ordered]@{
        path = $relativePath.Replace('\', '/')
        size_bytes = $file.Length
        sha256 = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    }
}

$manifest = [ordered]@{
    schema_version = 'urbancool-public-release-manifest-1'
    generated_at_utc = [DateTime]::UtcNow.ToString('o')
    source = 'reports/phase18_parallel_development/webgis_prototype'
    release_root = 'reports/webgis_public_release/repository'
    annual_scope = 2025
    file_count = $entries.Count
    total_bytes = $totalBytes
    files = $entries
}

$manifestPath = Join-Path $reportRoot 'PUBLIC_RELEASE_MANIFEST.json'
$manifest | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $manifestPath -Encoding utf8
Write-Output $manifestPath
