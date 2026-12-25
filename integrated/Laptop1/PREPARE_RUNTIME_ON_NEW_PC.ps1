# OPTIONAL on a target Windows PC: requires radioconda_runtime_win64.zip created on the source PC.
# Extracts into THIS FOLDER/runtime and performs prefix relocation once. OS USB drivers are NOT installed.
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$archive=Join-Path $PSScriptRoot 'radioconda_runtime_win64.zip'
$dest=Join-Path $PSScriptRoot 'runtime'
if (-not (Test-Path -LiteralPath $archive -PathType Leaf)) { throw 'Missing radio runtime archive. Run BUILD_PORTABLE_RUNTIME.ps1 on the source PC first, or install radioconda normally.' }
if (Test-Path -LiteralPath $dest) { throw 'runtime directory already exists. To avoid breaking a previously prepared environment, nothing changed.' }
Write-Host 'Unpacking the archive into:' $dest
Expand-Archive -LiteralPath $archive -DestinationPath $dest
$unpack=Join-Path $dest 'Scripts\conda-unpack.exe'
if (-not (Test-Path -LiteralPath $unpack -PathType Leaf)) {
    Write-Host 'conda-unpack utility is absent: cannot guarantee prefix relocation.' -ForegroundColor Yellow
    throw 'Install an official radioconda environment instead; do not claim this runtime is portable.'
}
& $unpack
if ($LASTEXITCODE -ne 0) { throw 'conda-unpack failed.' }
Write-Host 'Relocation completed for this folder on this PC. Run CHECK_THIS_PC.bat to verify GNU Radio/UHD.'
