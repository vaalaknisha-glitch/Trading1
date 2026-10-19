# Stops the 5m scanner (backend.multi_market) for good: same safety checks as restart_multi_market.ps1,
# but nothing is started afterwards. Decision of the owner 14.10.2026 (FINDINGS §17: no edge).
$ErrorActionPreference = 'Stop'
$taskRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$python = Join-Path $taskRoot '.venv\Scripts\pythonw.exe'
$url = 'http://127.0.0.1:8780'
# Marker for the restart helper's watchdog: the owner wants the scanner off, do not start it automatically.
$offMarker = Join-Path $taskRoot 'data\control\scanner.disabled'
function Set-OffMarker { New-Item -ItemType Directory -Force (Split-Path $offMarker) | Out-Null; Set-Content -LiteralPath $offMarker -Value (Get-Date -Format s) }
function Get-Owners {
    @(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object LocalPort -eq 8780 | Select-Object -ExpandProperty OwningProcess -Unique)
}
try {
    $owners = @(Get-Owners)
    if ($owners.Count -eq 0) { Set-OffMarker; Write-Host 'Scanner is not running. Nothing to stop.'; exit 0 }
    if ($owners.Count -gt 1) { throw 'More than one port owner; nothing stopped.' }
    $target = Get-CimInstance Win32_Process -Filter "ProcessId=$($owners[0])"
    $parent = Get-CimInstance Win32_Process -Filter "ProcessId=$($target.ParentProcessId)"
    if ($target.CommandLine -notmatch '\s-m\s+backend\.multi_market\s*$' -or
        ($target.ExecutablePath -ine $python -and $parent.ExecutablePath -ine $python)) {
        throw 'Port 8780 belongs to an unrecognized process. Nothing stopped.'
    }
    $status = Invoke-RestMethod "$url/api/status" -TimeoutSec 10
    # Unknown live state = do not stop (same rule as restart_multi_market.ps1).
    if ($null -eq $status.real -or $null -eq $status.paper) { throw 'Unexpected service on port 8780. Nothing stopped.' }
    if ($status.real.armed -or $status.real.position -or $status.real.pending) {
        throw 'Real trading is active, a real position is open, or an order is pending. Nothing stopped.'
    }
    Set-OffMarker  # before stopping: the watchdog must not start it again while the port closes
    Stop-Process -Id $target.ProcessId
    $deadline = [DateTime]::UtcNow.AddSeconds(15)
    while (@(Get-Owners).Count -gt 0 -and [DateTime]::UtcNow -lt $deadline) { Start-Sleep -Milliseconds 300 }
    if (@(Get-Owners).Count -gt 0) { throw 'Port did not close.' }
    Write-Host 'Scanner stopped. Its database and models are kept. Start again: Start-Multi-Market.bat'
    exit 0
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
