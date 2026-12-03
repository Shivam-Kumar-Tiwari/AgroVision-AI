$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $Root '.venv\Scripts\python.exe'
if (Test-Path -LiteralPath $VenvPython) { & $VenvPython --version }
else { try { py --list } catch { Write-Output 'Install Python 3.11 x64 from python.org.' } }
try { node --version } catch { Write-Output 'Install Node.js LTS from nodejs.org.' }
try { npm.cmd --version } catch { Write-Output 'npm is unavailable on PATH.' }
if (Get-Command git -ErrorAction SilentlyContinue) { git --version }
Get-PSDrive (Get-Item $Root).PSDrive.Name | Select-Object Name, Used, Free
try {
    $Memory = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
    Write-Output ("RAM {0:N1} GiB" -f ($Memory / 1GB))
} catch { Write-Output 'Physical RAM could not be queried.' }
if (Test-Path -LiteralPath $VenvPython) { & $VenvPython -m pip check }
