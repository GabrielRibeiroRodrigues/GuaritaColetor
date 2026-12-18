@echo off
rem Abre no Bloco de Notas uma copia do log do coletor tirada agora (o original fica em uso pelo coletor).
rem Para atualizar, feche o Bloco de Notas e rode de novo.
powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "%~dp0abrir-log.ps1" %*
