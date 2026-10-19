param([switch]$CheckOnly, [switch]$Yes)
$ErrorActionPreference = 'Stop'
$taskRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$python = Join-Path $taskRoot '.venv\Scripts\pythonw.exe'
$url = 'http://127.0.0.1:8780'
$mutex = [Threading.Mutex]::new($false, 'Local\TradeGuardMultiMarketRestart')
$locked = $false
function Get-Owners {
    @(Get-NetTCPConnection -State Listen | Where-Object LocalPort -eq 8780 | Select-Object -ExpandProperty OwningProcess -Unique)
}
function Read-Status {
    $status = Invoke-RestMethod "$url/api/status" -TimeoutSec 10
    if ($null -eq $status.real -or $null -eq $status.paper) { throw 'Unexpected service on port 8780. Nothing stopped.' }
    return $status
}
function Assert-RestartSafe($status) {
    if ($status.real.armed -or $status.real.position -or $status.real.pending) {
        throw 'Real trading is active, a real position is open, or an order is pending. Restart cancelled. Disable new real entries and wait until the position and pending orders are resolved.'
    }
}
try {
    try { $locked = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $locked = $true }
    if (-not $locked) { throw 'Another restart is already running.' }
    if (-not (Test-Path -LiteralPath $python)) { throw 'Project Python runtime not found.' }
    $owners = @(Get-Owners)
    if ($owners.Count -gt 1) { throw 'More than one port owner; nothing stopped.' }
    $target = $null
    if ($owners.Count -eq 1) {
        $target = Get-CimInstance Win32_Process -Filter "ProcessId=$($owners[0])"
        $parent = Get-CimInstance Win32_Process -Filter "ProcessId=$($target.ParentProcessId)"
        if ($target.CommandLine -notmatch '\s-m\s+backend\.multi_market\s*$' -or
            ($target.ExecutablePath -ine $python -and $parent.ExecutablePath -ine $python)) {
            throw 'Port 8780 belongs to an unrecognized process. Nothing stopped.'
        }
        $status = Read-Status
        Assert-RestartSafe $status
        if ($CheckOnly) { Write-Host 'CHECK OK: recognized server; no active real position/order. No processes changed.'; return }
        Write-Host 'After restart the scanner reconnects with the saved API key; new real entries stay off until Start is pressed.'
        Write-Host 'Saved history/models remain. Open virtual observations will be marked as interrupted.'
        if (-not $Yes -and (Read-Host 'Type RESTART to continue') -cne 'RESTART') { Write-Host 'Cancelled.'; return }
        # Recheck immediately before stopping; do not stop unrelated Python workers.
        Assert-RestartSafe (Read-Status)
        $fresh = Get-CimInstance Win32_Process -Filter "ProcessId=$($target.ProcessId)"
        if ($fresh.CreationDate -ne $target.CreationDate) { throw 'Process identity changed; cancelled.' }
        Stop-Process -Id $target.ProcessId
        $deadline = [DateTime]::UtcNow.AddSeconds(15)
        while (@(Get-Owners).Count -gt 0 -and [DateTime]::UtcNow -lt $deadline) { Start-Sleep -Milliseconds 300 }
        if (@(Get-Owners).Count -gt 0) { throw 'Port did not close; no second server started.' }
    } elseif ($CheckOnly) { Write-Host 'CHECK OK: server is not running. No processes changed.'; return }
    Start-Process -FilePath $python -ArgumentList '-m','backend.multi_market' -WorkingDirectory $taskRoot -WindowStyle Hidden
    Remove-Item -LiteralPath (Join-Path $taskRoot 'data\control\scanner.disabled') -ErrorAction SilentlyContinue
    $deadline = [DateTime]::UtcNow.AddSeconds(60)
    do {
        Start-Sleep -Milliseconds 500
        try { $ready = Read-Status } catch { $ready = $null }
        if ($ready) { Write-Host "TradeGuard restarted: $url"; exit 0 }
    } while ([DateTime]::UtcNow -lt $deadline)
    throw 'Startup not confirmed. See data\multi_market\server.err. Do not start duplicate processes.'
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
} finally {
    if ($locked) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
