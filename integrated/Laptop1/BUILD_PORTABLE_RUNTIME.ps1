# OPTIONAL: execute on a Windows PC already running this project with a tested radioconda.
# Outputs an environment archive into this folder; does not overwrite project Python sources.
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
. (Join-Path $PSScriptRoot 'Find_RadioPython.ps1')
$py=Find-RadioPython
$prefix = Split-Path -Parent $py
$archive = Join-Path $PSScriptRoot 'radioconda_runtime_win64.zip'
Write-Host 'Source environment:' $prefix
Write-Host 'Output archive:' $archive
Write-Host 'This archive can be hundreds of MB or multiple GB. A packed environment may still require OS USB drivers.'
if ((Read-Host 'Type PACK to begin') -cne 'PACK') { Write-Host 'Cancelled'; exit 0 }
& $py -c 'import conda_pack' 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host 'conda-pack is not installed in this radioconda environment.' -ForegroundColor Yellow
    Write-Host ('To add it, run: & "' + $py + '" -m pip install conda-pack')
    throw 'Install conda-pack first, then rerun this script.'
}
& $py -c 'import conda_pack,sys; conda_pack.pack(prefix=sys.argv[1],output=sys.argv[2],format="zip")' $prefix $archive
if ($LASTEXITCODE -ne 0) { throw 'conda-pack failed; keep the existing environment unchanged.' }
Write-Host 'Portable environment archive written. Copy this FULL folder, including the archive, to the new Windows PC.'
