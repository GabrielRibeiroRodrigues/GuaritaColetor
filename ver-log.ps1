# Mostra ao vivo o que o coletor está fazendo: placas lidas, status por minuto, câmera, rede e reinícios.
# Feche a janela para sair (o coletor continua rodando normalmente).
$Host.UI.RawUI.WindowTitle = 'GuaritaColetor - acompanhamento ao vivo'
$log = Join-Path $PSScriptRoot 'logs\guarita.log'
Write-Host 'GuaritaColetor - acompanhamento ao vivo (feche a janela para sair; o coletor continua rodando)' -ForegroundColor Cyan
Write-Host ''
Get-Content $log -Tail 30 -Wait -Encoding UTF8 | ForEach-Object {
    $l = $_
    if ($l -match 'Leitura: placa') { Write-Host $l -ForegroundColor Green }
    elseif ($l -match '\[cam-\d+\] frames=') { Write-Host $l -ForegroundColor Gray }
    elseif ($l -match 'ERROR|Memória no limite') { Write-Host $l -ForegroundColor Red }
    elseif ($l -match 'WARNING') { Write-Host $l -ForegroundColor Yellow }
    elseif ($l -match 'Coletor iniciado|Conectado ao stream|Preview ligado|aquecido|repetida') { Write-Host $l -ForegroundColor White }
}
