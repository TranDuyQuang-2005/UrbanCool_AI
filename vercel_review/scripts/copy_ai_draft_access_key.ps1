$ErrorActionPreference = "Stop"
$reviewKeyPath = Join-Path $PSScriptRoot "..\.review-access-key.local"
if (-not (Test-Path -LiteralPath $reviewKeyPath)) {
    throw "Không tìm thấy .review-access-key.local. Không thể dẫn xuất AI key."
}
$reviewKey = (Get-Content -LiteralPath $reviewKeyPath -Raw).Trim()
$hmac = [System.Security.Cryptography.HMACSHA256]::new(
    [System.Text.Encoding]::UTF8.GetBytes($reviewKey)
)
$bytes = $hmac.ComputeHash(
    [System.Text.Encoding]::UTF8.GetBytes("urbancool-ai-draft-v1")
)
$aiKey = ([BitConverter]::ToString($bytes)).Replace("-", "").ToLowerInvariant()
Set-Clipboard -Value $aiKey
Write-Output "Đã sao chép AI draft access key vào clipboard. Không dán key vào chat, URL, Git hoặc log."
