$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$pythonPath = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$outputDirectory = Join-Path $PSScriptRoot 'data\ada_bot\paper'
New-Item -ItemType Directory -Force -Path $outputDirectory | Out-Null
$botProcess = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match '-m backend\.ada_bot(?:\s|$)' -and $_.CommandLine -notmatch '--mode\s+real' }
if (-not $botProcess) {
    Start-Process -FilePath $pythonPath -ArgumentList '-m','backend.ada_bot' -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $outputDirectory 'runner.log') -RedirectStandardError (Join-Path $outputDirectory 'runner-error.log')
}
$dashboardProcess = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'backend\.ada_bot\.dashboard:app' }
if (-not $dashboardProcess) {
    Start-Process -FilePath $pythonPath -ArgumentList '-m','uvicorn','backend.ada_bot.dashboard:app','--host','127.0.0.1','--port','8767' -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $outputDirectory 'dashboard.log') -RedirectStandardError (Join-Path $outputDirectory 'dashboard-error.log')
}
Write-Host 'ADA paper bot: http://127.0.0.1:8767/ (REAL ORDERS DISABLED)'
