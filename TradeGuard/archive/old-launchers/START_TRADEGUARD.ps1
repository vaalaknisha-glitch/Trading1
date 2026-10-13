param(
    [ValidateSet('Launcher', 'Backend', 'Frontend')]
    [string]$Role = 'Launcher',
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
Set-Location -LiteralPath $root

# Child consoles deliberately remain visible for logs. Credentials are loaded
# only by the existing backend script, never by this launcher or the batch file.
if ($Role -ne 'Launcher') {
    try {
        if ($Role -eq 'Backend') {
            $Host.UI.RawUI.WindowTitle = 'TradeGuard Backend'
            & (Join-Path $root 'START_BYBIT_BACKEND.ps1')
        } else {
            $Host.UI.RawUI.WindowTitle = 'TradeGuard Frontend'
            Set-Location -LiteralPath (Join-Path $root 'frontend')
            & npm.cmd run dev -- --host 127.0.0.1 --port 5173 --strictPort
        }
        Write-Host "TradeGuard $Role stopped. See logs above."
    } catch {
        Write-Host "TradeGuard $Role could not start. Check installed dependencies and the existing secure backend setup."
    }
    return
}

function Get-Listeners([int]$Port) {
    @(Get-NetTCPConnection -State Listen -ErrorAction Stop | Where-Object LocalPort -eq $Port)
}

function Test-TradeGuard([int]$Port, [string]$Kind) {
    try {
        $listeners = @(Get-Listeners $Port)
        if ($listeners.Count -eq 0) { return $false }
        foreach ($owner in @($listeners.OwningProcess | Select-Object -Unique)) {
            $process = Get-CimInstance Win32_Process -Filter "ProcessId=$owner" -ErrorAction Stop
            if ($Kind -eq 'Backend') {
                if ($process.CommandLine -notmatch 'uvicorn\s+backend\.api\.app:app') { return $false }
            } else {
                $vitePath = Join-Path $root 'frontend\node_modules\vite\bin\vite.js'
                $scriptMatch = [regex]::Match($process.CommandLine, '"([^"]*vite[\\/]bin[\\/]vite\.js)"')
                if (-not $scriptMatch.Success -or
                    [System.IO.Path]::GetFullPath($scriptMatch.Groups[1].Value) -ine $vitePath) { return $false }
            }
        }
        if ($Kind -eq 'Backend') {
            $health = Invoke-RestMethod 'http://127.0.0.1:8000/health' -TimeoutSec 2
            $api = Invoke-RestMethod 'http://127.0.0.1:8000/openapi.json' -TimeoutSec 2
            return ($health.status -eq 'ok' -and $api.info.title -eq 'TradeGuard Developer API')
        }
        $page = Invoke-WebRequest 'http://127.0.0.1:5173/' -UseBasicParsing -TimeoutSec 2
        return ($page.StatusCode -eq 200 -and $page.Content -match 'TradeGuard')
    } catch { return $false }
}

function Assert-PortSafe([int]$Port, [string]$Kind) {
    $listeners = @(Get-Listeners $Port)
    if ($listeners.Count -gt 0 -and -not (Test-TradeGuard $Port $Kind)) {
        $owners = ($listeners.OwningProcess | Select-Object -Unique) -join ', '
        throw "Port $Port is occupied by PID(s) $owners; not a healthy identifiable TradeGuard $Kind. Nothing was stopped."
    }
}

function Start-OrReuse([int]$Port, [string]$Kind) {
    Assert-PortSafe $Port $Kind
    if (Test-TradeGuard $Port $Kind) {
        Write-Host "Reusing healthy TradeGuard $Kind on port $Port."
        return
    }
    $worker = Start-Process -FilePath 'powershell.exe' -WorkingDirectory $root -WindowStyle Normal -PassThru `
        -ArgumentList @('-NoProfile', '-NoExit', '-ExecutionPolicy', 'Bypass', '-File',
                        ('"' + $PSCommandPath + '"'), '-Role', $Kind)
    Write-Host "Starting TradeGuard $Kind (console PID $($worker.Id)), port $Port..."
    $deadline = [DateTime]::UtcNow.AddSeconds(45)
    do {
        if (Test-TradeGuard $Port $Kind) {
            Write-Host "TradeGuard $Kind is ready."
            return
        }
        Start-Sleep -Milliseconds 400
    } while ([DateTime]::UtcNow -lt $deadline -and -not $worker.HasExited)
    $owners = (@(Get-Listeners $Port).OwningProcess | Select-Object -Unique) -join ', '
    throw "TradeGuard $Kind did not become ready on port $Port within 45 seconds. Listener PID(s): $owners. Check its log window. Existing processes were left running."
}

$mutex = [System.Threading.Mutex]::new($false, 'Local\TradeGuardOneClickLauncher')
$locked = $false
try {
    try { $locked = $mutex.WaitOne(0) }
    catch [System.Threading.AbandonedMutexException] { $locked = $true }
    if (-not $locked) { throw 'TradeGuard startup is already in progress. Wait for the first launcher.' }
    foreach ($relative in @('START_BYBIT_BACKEND.ps1', 'frontend\package.json', 'frontend\node_modules\vite\bin\vite.js')) {
        if (-not (Test-Path -LiteralPath (Join-Path $root $relative) -PathType Leaf)) {
            throw "Required project file/dependency missing: $relative. Install project dependencies once, then retry."
        }
    }
    # Check BOTH ports before starting anything. Never terminate a port owner.
    Assert-PortSafe 8000 'Backend'
    Assert-PortSafe 5173 'Frontend'
    if (-not (Test-TradeGuard 8000 'Backend')) {
        if (-not (Get-Command python -ErrorAction SilentlyContinue)) { throw 'Python is not available on PATH.' }
        foreach ($name in @('bybit_env.txt', 'bybit_key.dpapi', 'bybit_secret.dpapi')) {
            if (-not (Test-Path -LiteralPath (Join-Path $root ".secrets\$name") -PathType Leaf)) {
                throw 'Secure Bybit setup is missing. Use the existing secure setup before launching.'
            }
        }
    }
    if (-not (Get-Command npm.cmd -ErrorAction SilentlyContinue)) { throw 'npm.cmd is not available on PATH.' }
    Start-OrReuse 8000 'Backend'
    Start-OrReuse 5173 'Frontend'
    if (-not $NoBrowser) { Start-Process 'http://127.0.0.1:5173/' }
    Write-Host 'TradeGuard ready: http://127.0.0.1:5173/'
} catch {
    # Only launcher-authored errors reach here; no credential material is read.
    Write-Host ('STARTUP FAILED: ' + $_.Exception.Message) -ForegroundColor Red
    exit 1
} finally {
    if ($locked) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
