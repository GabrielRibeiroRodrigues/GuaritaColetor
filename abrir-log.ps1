# Abre o log do coletor no Bloco de Notas. O guarita.log fica aberto pelo coletor enquanto ele roda, e o
# Bloco de Notas não consegue abrir arquivo em uso; por isso abrimos uma CÓPIA tirada agora.
param([string]$Nome = 'guarita.log')
$origem = Join-Path $PSScriptRoot "logs\$Nome"
$copia = Join-Path $PSScriptRoot ("logs\" + [IO.Path]::GetFileNameWithoutExtension($Nome) + '-copia.txt')
if (-not (Test-Path $origem)) { Write-Host "Log não encontrado: $origem" -ForegroundColor Red; pause; exit 1 }
# Lê permitindo que o coletor continue escrevendo (FileShare.ReadWrite)
$in = [IO.File]::Open($origem, 'Open', 'Read', 'ReadWrite')
try {
    $out = [IO.File]::Create($copia)
    try { $in.CopyTo($out) } finally { $out.Close() }
} finally { $in.Close() }
Start-Process notepad.exe -ArgumentList "`"$copia`""
