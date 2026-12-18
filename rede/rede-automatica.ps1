# Ajuste automático da rede da câmera. Roda como tarefa do sistema (GuaritaRede) desde que o PC liga.
#
# Padrão da guarita: Ethernet com IP fixo 10.12.8.250, máscara 255.255.255.0, SEM gateway e SEM DNS
# (a rede das câmeras não tem saída; a internet, quando houver, vem pelo Wi-Fi).
#
# A cada verificação:
#   - Ethernet com IP automático de um roteador (DHCP com endereço) -> rede "normal" (ex.: escritório):
#     NÃO mexe. Para voltar a esse modo de propósito, use voltar-rede-automatica.bat.
#   - DHCP sem resposta por 45 s (rede das câmeras) -> aplica o IP fixo padrão.
#   - IP fixo diferente do padrão (ex.: sobra de configuração antiga) -> aplica o padrão.
#   - Depois só verifica (e registra) se a câmera do .env responde na porta RTSP. Nunca troca de câmera
#     sozinha: a rede da guarita tem dezenas de câmeras e o endereço certo é o que está no .env.
#
# Uso manual (administrador): .\rede-automatica.ps1 -UmaVez     Log: logs\rede.log
param(
    [string]$Adaptador = 'Ethernet',
    [string]$IpFixo = '10.12.8.250',
    [int]$Prefixo = 24,              # 255.255.255.0
    [int]$EsperaDhcpS = 45,
    [switch]$UmaVez
)

$projeto = Split-Path $PSScriptRoot -Parent
$envFile = Join-Path $projeto '.env'
$logDir = Join-Path $projeto 'logs'
New-Item -ItemType Directory -Force $logDir | Out-Null
$logFile = Join-Path $logDir 'rede.log'
$script:semDhcpDesde = $null

function Write-Log([string]$msg) {
    $linha = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg"
    Write-Host $linha
    try {
        if ((Test-Path $logFile) -and (Get-Item $logFile).Length -gt 2MB) { Move-Item $logFile "$logFile.1" -Force }
        Add-Content -Path $logFile -Value $linha -Encoding UTF8
    } catch {}
}

function Test-Porta([string]$ip, [int]$ms = 1500) {
    $c = New-Object Net.Sockets.TcpClient
    try { $ar = $c.BeginConnect($ip, 554, $null, $null); return ($ar.AsyncWaitHandle.WaitOne($ms) -and $c.Connected) }
    catch { return $false } finally { $c.Close() }
}

function Get-CameraHost {
    if (-not (Test-Path $envFile)) { return '' }
    $linha = Get-Content $envFile -Encoding UTF8 | Where-Object { $_ -like 'GUARITA_RTSP_CAM01=*' } | Select-Object -First 1
    if ($linha -match '@([^:/@]+)(:\d+)?/') { return $Matches[1] }
    return ''
}

function Get-EstadoRede([int]$idx) {
    $ipif = Get-NetIPInterface -InterfaceIndex $idx -AddressFamily IPv4
    $enderecos = @(Get-NetIPAddress -InterfaceIndex $idx -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notlike '169.254.*' })
    $gateway = @(Get-NetRoute -InterfaceIndex $idx -DestinationPrefix '0.0.0.0/0' -ErrorAction SilentlyContinue)
    $dns = @((Get-DnsClientServerAddress -InterfaceIndex $idx -AddressFamily IPv4 -ErrorAction SilentlyContinue).ServerAddresses)
    [pscustomobject]@{
        Dhcp       = ($ipif.Dhcp -eq 'Enabled')
        Enderecos  = @($enderecos | ForEach-Object IPAddress)
        NoPadrao   = ($enderecos.Count -eq 1 -and $enderecos[0].IPAddress -eq $IpFixo -and
                      $enderecos[0].PrefixLength -eq $Prefixo -and $gateway.Count -eq 0 -and $dns.Count -eq 0)
    }
}

function Set-IpFixo([int]$idx) {
    Set-NetIPInterface -InterfaceIndex $idx -AddressFamily IPv4 -Dhcp Disabled
    Get-NetIPAddress -InterfaceIndex $idx -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Remove-NetIPAddress -Confirm:$false -ErrorAction SilentlyContinue
    Get-NetRoute -InterfaceIndex $idx -DestinationPrefix '0.0.0.0/0' -ErrorAction SilentlyContinue |
        Remove-NetRoute -Confirm:$false -ErrorAction SilentlyContinue
    New-NetIPAddress -InterfaceIndex $idx -IPAddress $IpFixo -PrefixLength $Prefixo | Out-Null
    Set-DnsClientServerAddress -InterfaceIndex $idx -ResetServerAddresses   # IP fixo + reset = sem DNS
    try { Set-NetConnectionProfile -InterfaceIndex $idx -NetworkCategory Private -ErrorAction Stop } catch {}
    Write-Log "IP fixo aplicado na Ethernet: $IpFixo/$Prefixo, sem gateway e sem DNS"
}

function Invoke-Verificacao {
    $nic = Get-NetAdapter -Name $Adaptador -ErrorAction SilentlyContinue
    if (-not $nic) { return "sem-adaptador: placa '$Adaptador' não encontrada" }
    if ($nic.Status -ne 'Up') { $script:semDhcpDesde = $null; return 'sem-cabo: cabo de rede da câmera desconectado' }

    $estado = Get-EstadoRede $nic.ifIndex
    if ($estado.Dhcp) {
        if ($estado.Enderecos.Count -gt 0) {
            $script:semDhcpDesde = $null
            return "rede-normal: Ethernet com IP automático ($($estado.Enderecos -join ', ')); não mexo na rede"
        }
        if (-not $UmaVez) {
            if (-not $script:semDhcpDesde) { $script:semDhcpDesde = Get-Date }
            if (((Get-Date) - $script:semDhcpDesde).TotalSeconds -lt $EsperaDhcpS) { return 'aguardando-dhcp' }
        }
        Set-IpFixo $nic.ifIndex
        Start-Sleep -Seconds 3
    } elseif (-not $estado.NoPadrao) {
        Write-Log "IP fixo fora do padrão ($($estado.Enderecos -join ', ')); corrigindo"
        Set-IpFixo $nic.ifIndex
        Start-Sleep -Seconds 3
    }
    $script:semDhcpDesde = $null

    $cam = Get-CameraHost
    if (-not $cam) { return 'sem-config: endereço da câmera não encontrado no .env' }
    if (Test-Porta $cam) { return "ok: rede no padrão ($IpFixo) e câmera respondendo em $cam" }
    return "sem-camera: rede no padrão ($IpFixo), mas a câmera $cam não responde na porta 554"
}

$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) { Write-Host 'Precisa rodar como administrador/sistema.' -ForegroundColor Red; exit 1 }

if ($UmaVez) { Write-Log "Verificação manual: $(Invoke-Verificacao)"; exit 0 }

Write-Log "Ajuste automático de rede iniciado (padrão: $IpFixo/$Prefixo, sem gateway e sem DNS)"
$ultimo = ''
while ($true) {
    try { $estado = Invoke-Verificacao } catch { $estado = "erro: $($_.Exception.Message)" }
    $tipo = ($estado -split ':')[0]
    if ($estado -ne $ultimo -and $tipo -ne 'aguardando-dhcp') { Write-Log $estado }  # só registra mudanças
    $ultimo = $estado
    switch ($tipo) {
        'ok'          { Start-Sleep -Seconds 60 }
        'rede-normal' { Start-Sleep -Seconds 60 }
        'sem-camera'  { Start-Sleep -Seconds 60 }
        default       { Start-Sleep -Seconds 10 }
    }
}
