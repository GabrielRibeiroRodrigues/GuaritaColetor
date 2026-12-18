@echo off
rem Duplo clique para iniciar o GuaritaColetor (repasse -Preview para ligar a pagina de preview)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0iniciar.ps1" %*
pause
