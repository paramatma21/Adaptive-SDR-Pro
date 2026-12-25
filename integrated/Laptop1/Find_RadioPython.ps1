# Dot-source this file from the launchers. It does not install or modify any software.
function Find-RadioPython {
    $prefixes = @()
    if ($env:ASDR_PYTHON) { $prefixes += $env:ASDR_PYTHON }
    $prefixes += (Join-Path $PSScriptRoot 'runtime\python.exe')
    if ($env:CONDA_PREFIX) { $prefixes += (Join-Path $env:CONDA_PREFIX 'python.exe') }
    if ($env:USERPROFILE) { $prefixes += (Join-Path $env:USERPROFILE 'radioconda\python.exe') }
    $prefixes += 'C:\ProgramData\radioconda\python.exe'
    $oldPath = $env:PATH
    foreach ($p in $prefixes) {
        if (-not $p -or -not (Test-Path -LiteralPath $p -PathType Leaf)) { continue }
        $prefix = Split-Path -Parent $p
        $env:PATH = "$(Join-Path $prefix 'Library\bin');$(Join-Path $prefix 'Scripts');$(Join-Path $prefix 'DLLs');$prefix;$oldPath"
        $check = 'import tkinter, numpy, scipy; from gnuradio import gr, uhd'
        & $p -c $check 2>$null
        if ($LASTEXITCODE -eq 0) { return $p }
    }
    $env:PATH = $oldPath
    throw "GNU Radio Python was not found. Run CHECK_THIS_PC.bat. Install radioconda or prepare a packed runtime."
}
