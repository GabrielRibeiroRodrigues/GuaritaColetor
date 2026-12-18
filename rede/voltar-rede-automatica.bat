@echo off
rem Volta a porta Ethernet para IP automatico (DHCP) - desfaz o configurar-rede-guarita (pede administrador)
net session >nul 2>&1 || (powershell -NoProfile -Command "Start-Process -Verb RunAs -FilePath '%~f0'" & exit /b)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0voltar-rede-automatica.ps1"
pause
