# Registers a daily Windows task that updates the rotation PAPER portfolio.
# Runs at 03:20 local time (after the 00:00 UTC daily close). If the PC was off,
# the task starts as soon as possible, and the update catches up on missed days.
$root = Split-Path -Parent $PSScriptRoot
$cmd = Join-Path $root "Rotation-Update.cmd"
$action = New-ScheduledTaskAction -Execute $cmd -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -Daily -At "03:20"
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 30) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName "TradeGuard Rotation PAPER" -Action $action -Trigger $trigger -Settings $settings `
    -Description "Daily update of the virtual rotation portfolio (no orders, public Bybit data)" -Force | Out-Null
Write-Host "Task 'TradeGuard Rotation PAPER' created: daily at 03:20, missed runs start when the PC is on."
Write-Host "Remove: Unregister-ScheduledTask -TaskName 'TradeGuard Rotation PAPER' -Confirm:`$false"
