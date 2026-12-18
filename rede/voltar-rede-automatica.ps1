# Desfaz o configurar-rede-guarita: volta a porta Ethernet para IP automático (DHCP), como estava.
param([string]$Adaptador = 'Ethernet')
$ErrorActionPreference = 'Stop'
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) { Write-Host 'Rode como administrador (use o voltar-rede-automatica.bat).' -ForegroundColor Red; exit 1 }

$nic = Get-NetAdapter -Name $Adaptador -ErrorAction Stop
Get-NetIPAddress -InterfaceIndex $nic.ifIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Remove-NetIPAddress -Confirm:$false -ErrorAction SilentlyContinue
Get-NetRoute -InterfaceIndex $nic.ifIndex -DestinationPrefix '0.0.0.0/0' -ErrorAction SilentlyContinue |
    Remove-NetRoute -Confirm:$false -ErrorAction SilentlyContinue
Set-NetIPInterface -InterfaceIndex $nic.ifIndex -AddressFamily IPv4 -Dhcp Enabled
Set-DnsClientServerAddress -InterfaceIndex $nic.ifIndex -ResetServerAddresses
ipconfig /renew "$($nic.Name)" | Out-Null
Write-Host "'$($nic.Name)' voltou para IP automático (DHCP)." -ForegroundColor Green
Get-NetIPAddress -InterfaceIndex $nic.ifIndex -AddressFamily IPv4 | Select-Object IPAddress, PrefixLength | Format-Table -AutoSize
