@echo off
rem Instala (uma vez so) o ajuste automatico de rede da camera, que roda toda vez que o PC liga. Pede administrador.
net session >nul 2>&1 || (powershell -NoProfile -Command "Start-Process -Verb RunAs -FilePath '%~f0'" & exit /b)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0instalar-rede-automatica.ps1"
pause
