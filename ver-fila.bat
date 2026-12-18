@echo off
rem Mostra o que esta guardado na fila local (data\outbox.sqlite): resumo + ultimas leituras. So leitura.
rem Para exportar tudo para o Excel:  ver-fila.bat --csv leituras.csv
chcp 65001 >nul
"%~dp0.venv-run\Scripts\python.exe" "%~dp0tools\ver_fila.py" %*
pause
