$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
. (Join-Path $PSScriptRoot 'Find_RadioPython.ps1')
try {
    $py = Find-RadioPython
    Write-Host 'Starting SDR TRANSMITTER using:' $py
    & $py -u (Join-Path $PSScriptRoot 'TX_GUI.py')
    if ($LASTEXITCODE -ne 0) { throw 'GUI process exited with an error.' }
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    Read-Host 'Press Enter to close'
}
