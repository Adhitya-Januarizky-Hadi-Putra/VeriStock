@echo off
title VeriStock Auto-Push Watcher
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\watch_and_autopush.ps1" -DebounceSeconds 12 -Branch main
pause
