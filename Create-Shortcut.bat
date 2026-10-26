@echo off
chcp 65001 >nul
rem Puts a "Vivaly T-Bot" shortcut with the bot's logo on the desktop (owner's request 26.10.2026).
rem The shortcut runs "Vivaly BOT.bat" next to this file. Safe to run again: it only rewrites the shortcut.
set "ICO=%~dp0TradeGuard\backend\panel\brand\vivaly-tbot.ico"
set "TARGET=%~dp0Vivaly BOT.bat"
powershell -NoProfile -Command ^
  "$d=[Environment]::GetFolderPath('Desktop'); $p=Join-Path $d 'Vivaly T-Bot.lnk'; $s=(New-Object -ComObject WScript.Shell).CreateShortcut($p);" ^
  "$s.TargetPath=$env:TARGET; $s.WorkingDirectory=(Split-Path $env:TARGET); $s.IconLocation=$env:ICO+',0'; $s.WindowStyle=7;" ^
  "$s.Description='Vivaly T-Bot'; $s.Save(); Write-Host ('Shortcut: '+$p)"
pause
