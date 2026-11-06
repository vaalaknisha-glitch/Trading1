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
# Owner 1.11.2026: the Bybit flow recorder is removed (the bot trades Binance): its old Windows task goes away too.
if (Get-ScheduledTask -TaskName "TradeGuard-Flow-Recorder" -ErrorAction SilentlyContinue) { Unregister-ScheduledTask -TaskName "TradeGuard-Flow-Recorder" -Confirm:$false }
# Per-second order book recorder of the bot's coins (owner 1.11.2026): own task at logon, the watchdog keeps it alive.
$bookAction = New-ScheduledTaskAction -Execute $py -Argument "-m backend.vivaly.book_recorder run" -WorkingDirectory $root
Register-ScheduledTask -TaskName "TradeGuard-Book-Recorder" -Action $bookAction -Trigger $trigger -Settings $settings `
    -Description "Per-second Binance order book of the bot coins, research only" -Force | Out-Null
Start-ScheduledTask -TaskName "TradeGuard-Book-Recorder"
Write-Host "Запись стакана раз в секунду (папка из data\vivaly\recordings.json): задача установлена и запущена."
# Full order book of 50 coins (owner 3.11.2026, 4.11: 37 fixed + 13 dynamic, ±15 %, big resting orders): own task at logon, the watchdog keeps it alive.
$deepAction = New-ScheduledTaskAction -Execute $py -Argument "-m backend.vivaly.deep_book run" -WorkingDirectory $root
Register-ScheduledTask -TaskName "TradeGuard-Deep-Book" -Action $deepAction -Trigger $trigger -Settings $settings `
    -Description "Full Binance order book of 50 coins (37 fixed + 13 dynamic), research only" -Force | Out-Null
Start-ScheduledTask -TaskName "TradeGuard-Deep-Book"
Write-Host "Запись полного стакана 50 монет (папка из data\vivaly\recordings.json): задача установлена и запущена."
# Book depth ±0.2…5 % of every bot coin every 30 s, Binance archive bookDepth format (owner 6.11.2026): own task, the watchdog keeps it alive.
$depthAction = New-ScheduledTaskAction -Execute $py -Argument "-m backend.vivaly.book_depth run" -WorkingDirectory $root
Register-ScheduledTask -TaskName "TradeGuard-Book-Depth" -Action $depthAction -Trigger $trigger -Settings $settings `
    -Description "Binance order book depth ±0.2-5 % of the bot coins every 30 s (bookDepth format), research" -Force | Out-Null
Start-ScheduledTask -TaskName "TradeGuard-Book-Depth"
Write-Host "Запись глубины стакана ±1/±2 % всех монет бота раз в 30 с: задача установлена и запущена."
# Liquidations of all coins + top-trader / global long-short of all USDT-M coins every 5 min (owner 6.11.2026): own task, the watchdog keeps it alive.
$liqAction = New-ScheduledTaskAction -Execute $py -Argument "-m backend.vivaly.liq_lsr run" -WorkingDirectory $root
Register-ScheduledTask -TaskName "TradeGuard-Liq-LSR" -Action $liqAction -Trigger $trigger -Settings $settings `
    -Description "Binance liquidations of all coins + top-trader long/short of all USDT-M coins, research" -Force | Out-Null
Start-ScheduledTask -TaskName "TradeGuard-Liq-LSR"
Write-Host "Запись ликвидаций и лонг/шорт топ-трейдеров всех монет: задача установлена и запущена."
Start-ScheduledTask -TaskName "TradeGuard Restart Helper"
Write-Host "Помощник перезапуска установлен и запущен."
Write-Host "Удалить: Unregister-ScheduledTask -TaskName 'TradeGuard Restart Helper' -Confirm:`$false"
