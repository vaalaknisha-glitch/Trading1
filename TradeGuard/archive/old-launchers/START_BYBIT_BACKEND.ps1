$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$env:BYBIT_ENV = (Get-Content ".\.secrets\bybit_env.txt" -Raw).Trim()

$keySecure = Get-Content ".\.secrets\bybit_key.dpapi" | ConvertTo-SecureString
$secretSecure = Get-Content ".\.secrets\bybit_secret.dpapi" | ConvertTo-SecureString

$env:BYBIT_API_KEY = [System.Net.NetworkCredential]::new('', $keySecure).Password
$env:BYBIT_API_SECRET = [System.Net.NetworkCredential]::new('', $secretSecure).Password

Write-Host "Bybit credentials loaded securely."
Write-Host "Environment: $env:BYBIT_ENV"

python scripts/check_bybit_readonly.py

if ($LASTEXITCODE -ne 0) {
    Write-Host "Bybit check failed. Backend was not started."
    exit $LASTEXITCODE
}

python -m uvicorn backend.api.app:app --host 127.0.0.1 --port 8000 --no-access-log