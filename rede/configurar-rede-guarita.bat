@echo off
rem Verificacao manual da rede da camera (normalmente nao e preciso: a tarefa GuaritaRede faz isso sozinha ao ligar)
net session >nul 2>&1 || (powershell -NoProfile -Command "Start-Process -Verb RunAs -FilePath '%~f0'" & exit /b)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0rede-automatica.ps1" -UmaVez
pause
