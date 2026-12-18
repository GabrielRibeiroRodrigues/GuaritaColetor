@echo off
rem Para o GuaritaColetor que roda em segundo plano (tarefa agendada, vigia, coletor e OCR)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0parar.ps1"
pause
