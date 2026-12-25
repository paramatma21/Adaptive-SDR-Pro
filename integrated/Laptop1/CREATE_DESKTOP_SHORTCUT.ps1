$ErrorActionPreference = 'Stop'
$desktop = [Environment]::GetFolderPath('Desktop')
$dest = Join-Path $desktop 'Adaptive SDR - Transmitter.lnk'
$ws = New-Object -ComObject WScript.Shell
$link = $ws.CreateShortcut($dest)
$link.TargetPath = Join-Path $PSScriptRoot 'START_SDR.bat'
$link.WorkingDirectory = $PSScriptRoot
$link.Description = 'Open Adaptive SDR Transmitter control panel'
$link.IconLocation = "$env:SystemRoot\System32\shell32.dll,14"
$link.Save()
Write-Host 'Shortcut created:' $dest
