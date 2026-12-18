# Instala a tarefa do sistema "GuaritaRede": roda o rede-automatica.ps1 como SYSTEM desde que o PC liga
# (antes de qualquer login), para sempre, reiniciando se cair. Precisa de administrador (uma vez só).
param([switch]$Remover)
$ErrorActionPreference = 'Stop'
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) { Write-Host 'Rode como administrador.' -ForegroundColor Red; exit 1 }

if ($Remover) {
    Unregister-ScheduledTask -TaskName GuaritaRede -Confirm:$false -ErrorAction SilentlyContinue
    Write-Host 'Tarefa GuaritaRede removida.'
    exit 0
}

$script = Join-Path $PSScriptRoot 'rede-automatica.ps1'
$action = New-ScheduledTaskAction -Execute 'powershell.exe' `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$script`"" -WorkingDirectory $PSScriptRoot
$trigger = New-ScheduledTaskTrigger -AtStartup
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew `
    -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -StartWhenAvailable
$principal = New-ScheduledTaskPrincipal -UserId 'SYSTEM' -LogonType ServiceAccount -RunLevel Highest
Register-ScheduledTask -TaskName GuaritaRede -Description 'Ajusta a rede da câmera da guarita (IP fixo sem roteador, acha a câmera)' `
    -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Force | Out-Null
Write-Host 'Tarefa GuaritaRede instalada: roda sozinha toda vez que o PC liga.' -ForegroundColor Green
Get-ScheduledTask GuaritaRede | Select-Object TaskName, State, @{n='Usuario'; e={$_.Principal.UserId}} | Format-Table -AutoSize
