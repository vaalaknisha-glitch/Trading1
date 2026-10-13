# Starts the capitulation PAPER bot at Windows logon and restarts it if it stops.
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\pythonw.exe"
$action = New-ScheduledTaskAction -Execute $py -Argument "-m backend.capitulation run" -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
    -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName "TradeGuard Capitulation PAPER" -Action $action -Trigger $trigger -Settings $settings `
    -Description "Capitulation + AI paper bot (public Binance data, no orders)" -Force | Out-Null
Start-ScheduledTask -TaskName "TradeGuard Capitulation PAPER"
Write-Host "Task 'TradeGuard Capitulation PAPER' installed and started (runs at logon, restarts on failure)."
Write-Host "Report: $root\data\capitulation\report.html"
Write-Host "Remove: Unregister-ScheduledTask -TaskName 'TradeGuard Capitulation PAPER' -Confirm:`$false"
