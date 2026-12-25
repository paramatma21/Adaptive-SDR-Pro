$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
. (Join-Path $PSScriptRoot 'Find_RadioPython.ps1')
try {
    $py = Find-RadioPython
    & $py -u (Join-Path $PSScriptRoot 'VERIFY_PROJECT.py')
    if ($LASTEXITCODE -ne 0) { throw 'Preflight check failed.' }
    Write-Host 'Hardware detection (only if USRP is plugged in):'
    $exes = @( (Join-Path (Split-Path -Parent $py) 'Library\bin\uhd_find_devices.exe'), (Join-Path (Split-Path -Parent $py) 'Scripts\uhd_find_devices.exe') )
    $find = $exes | Where-Object {Test-Path -LiteralPath $_} | Select-Object -First 1
    if ($find) { & $find } else { Write-Host 'uhd_find_devices not located. Use UHD utilities in radioconda Prompt.' }
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
}
Read-Host 'Press Enter to close'
