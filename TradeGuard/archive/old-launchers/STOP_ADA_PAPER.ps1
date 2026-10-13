$ErrorActionPreference = 'Stop'
$botProcesses = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -notmatch '--mode\s+real' -and ($_.CommandLine -match '-m backend\.ada_bot(?:\s|$)' -or $_.CommandLine -match 'backend\.ada_bot\.dashboard:app') }
foreach ($botProcess in $botProcesses) { Stop-Process -Id $botProcess.ProcessId }
Write-Host 'ADA paper bot stopped. Other TradeGuard processes were not stopped.'
