# Inicia o GuaritaColetor: carrega .env (RTSP e chave da API) e roda o coletor.
# Uso:  .\iniciar.ps1            (normal, roda uma vez)
#       .\iniciar.ps1 -Preview   (com a página de preview em http://localhost:8888/)
#       .\iniciar.ps1 -Sempre    (modo automático: reinicia sozinho se cair; usado pela tarefa agendada)
param([switch]$Preview, [switch]$Sempre)

Set-Location $PSScriptRoot
$logDir = Join-Path $PSScriptRoot 'logs'
New-Item -ItemType Directory -Force $logDir | Out-Null
$logFile = Join-Path $logDir 'iniciar.log'

function Write-Log([string]$msg, [string]$cor = 'Gray') {
    $linha = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg"
    Write-Host $linha -ForegroundColor $cor
    Add-Content -Path $logFile -Value $linha -Encoding UTF8
}

# Carrega o .env e confere o que é obrigatório. Retorna $true se estiver tudo certo.
function Test-Pronto {
    $envFile = Join-Path $PSScriptRoot '.env'
    if (-not (Test-Path $envFile)) { Write-Log "ERRO: arquivo .env não encontrado em $envFile" Red; return $false }
    foreach ($line in Get-Content $envFile -Encoding UTF8) {
        $line = $line.Trim()
        if (-not $line -or $line.StartsWith('#') -or -not $line.Contains('=')) { continue }
        $i = $line.IndexOf('=')
        Set-Item -Path "Env:$($line.Substring(0, $i).Trim())" -Value $line.Substring($i + 1).Trim().Trim('"')
    }
    foreach ($v in 'GUARITA_RTSP_CAM01', 'GUARITA_API_KEY_CAM01') {
        if (-not (Get-Item "Env:$v" -ErrorAction SilentlyContinue).Value) { Write-Log "ERRO: $v está vazio no .env" Red; return $false }
    }
    if (-not (Test-Path (Join-Path $PSScriptRoot 'bestn.pt'))) { Write-Log 'ERRO: bestn.pt não encontrado na pasta do projeto' Red; return $false }
    return $true
}

# RTSP por TCP, desiste de leitura parada em 5 s; OpenCV não escreve a URL (com senha) nos logs.
$env:OPENCV_FFMPEG_CAPTURE_OPTIONS = 'rtsp_transport;tcp|timeout;5000000'
$env:OPENCV_LOG_LEVEL = 'ERROR'
if ($Preview) { $env:GUARITA_PREVIEW = '1'; Write-Host 'Preview: http://localhost:8888/' }
$python = Join-Path $PSScriptRoot '.venv-run\Scripts\python.exe'

if (-not $Sempre) {
    if (-not (Test-Pronto)) { exit 1 }
    & $python -m guarita --config config.toml
    exit $LASTEXITCODE
}

# Modo automático: nunca desiste. Relê o .env a cada tentativa (dá para preencher a chave sem reiniciar o PC).
Write-Log 'Modo automático iniciado' Green
while ($true) {
    if (Test-Pronto) {
        Write-Log 'Iniciando coletor' Green
        & $python -m guarita --config config.toml
        # Reinícios por memória e quedas do coletor são tratados dentro do programa (vigia, ver logs\vigia.log);
        # chegar aqui significa que o próprio vigia parou (ex.: configuração inválida).
        Write-Log "Vigia terminou (código $LASTEXITCODE); reiniciando em 10 s" Yellow
        Start-Sleep -Seconds 10
    } else {
        Write-Log 'Configuração incompleta; nova tentativa em 60 s' Yellow
        Start-Sleep -Seconds 60
    }
}
