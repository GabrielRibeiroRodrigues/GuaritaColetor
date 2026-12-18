@echo off
rem Mostra ao vivo o log do coletor (placas lidas em verde, avisos em amarelo, erros em vermelho)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0ver-log.ps1"
