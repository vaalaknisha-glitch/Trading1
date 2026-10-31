# Installs the restart helper: starts hidden at Windows logon (no admin rights needed) and right now.
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\pythonw.exe"
$action = New-ScheduledTaskAction -Execute $py -Argument "scripts\restart_helper.py" -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
    -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName "TradeGuard Restart Helper" -Action $action -Trigger $trigger -Settings $settings `
    -Description "Restarts PAPER bots when Claude drops a flag in data\control" -Force | Out-Null
# Stop only the old helper. Stop-ScheduledTask would end the task's whole job, killing the bots the helper started.
Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -like '*restart_helper.py*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
Start-Sleep 2
# Owner 30.10.2026: the Bybit flow recorder is switched off (the bot never used it): its task off, its process stopped.
if (Get-ScheduledTask -TaskName "TradeGuard-Flow-Recorder" -ErrorAction SilentlyContinue) { Disable-ScheduledTask -TaskName "TradeGuard-Flow-Recorder" | Out-Null }
# Per-second order book recorder of the bot's coins (owner 1.11.2026): own task at logon, the watchdog keeps it alive.
$bookAction = New-ScheduledTaskAction -Execute $py -Argument "-m backend.vivaly.book_recorder run" -WorkingDirectory $root
Register-ScheduledTask -TaskName "TradeGuard-Book-Recorder" -Action $bookAction -Trigger $trigger -Settings $settings `
    -Description "Per-second Binance order book of the bot coins, research only" -Force | Out-Null
Start-ScheduledTask -TaskName "TradeGuard-Book-Recorder"
Write-Host "Запись стакана раз в секунду (data\vivaly\book): задача установлена и запущена."
Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -like '*backend.flow_recorder run*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
Write-Host "Запись данных Bybit выключена (включить вручную: Restart-Flow-Recorder.bat)."
Start-ScheduledTask -TaskName "TradeGuard Restart Helper"
Write-Host "Помощник перезапуска установлен и запущен."
Write-Host "Удалить: Unregister-ScheduledTask -TaskName 'TradeGuard Restart Helper' -Confirm:`$false"
