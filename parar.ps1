# Para o GuaritaColetor que roda em segundo plano: a tarefa agendada e a árvore de processos
# (iniciar.ps1 -> vigia -> coletor -> pool de OCR).
Stop-ScheduledTask -TaskName GuaritaColetor -ErrorAction SilentlyContinue

$alvos = Get-CimInstance Win32_Process | Where-Object {
    ($_.Name -eq 'powershell.exe' -and $_.CommandLine -like '*iniciar.ps1*') -or
    ($_.Name -eq 'python.exe' -and $_.CommandLine -match '-m\s+guarita')
}
foreach ($p in $alvos) {
    if ($p.ProcessId -eq $PID) { continue }
    # /T derruba a árvore inteira (inclui o Python real atrás do lançador do venv e o pool de OCR)
    taskkill /PID $p.ProcessId /T /F 2>$null | Out-Null
}
Write-Host "GuaritaColetor parado ($(@($alvos).Count) processo(s) principal(is) encerrado(s))."
