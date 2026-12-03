param([switch]$Development)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$Npm = Get-Command npm.cmd -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $Npm) { throw 'Install Node.js 22.12 or later with npm from https://nodejs.org/en/download, then open a new terminal.' }
. (Join-Path $PSScriptRoot 'python_environment.ps1')
Initialize-ProjectPython -Root $Root -Bootstrap
$BootstrapScript = Join-Path $PSScriptRoot 'bootstrap_dependencies.py'
$Setup = Start-Process -FilePath $Python -ArgumentList ('"{0}"' -f $BootstrapScript) -WorkingDirectory $Root -NoNewWindow -Wait -PassThru
if ($Setup.ExitCode -ne 0) { throw "Backend dependency setup failed (exit code $($Setup.ExitCode))." }

Push-Location $Root
try {
    if ($Development) {
        & $Python -m pip install -r backend/requirements-dev.txt
        if ($LASTEXITCODE) { throw 'Development dependency installation failed.' }
    }
    & $Npm.Source --prefix frontend ci --no-audit --no-fund
    if ($LASTEXITCODE) { throw 'Frontend dependency installation failed.' }
    & $Npm.Source --prefix frontend run build
    if ($LASTEXITCODE) { throw 'Frontend build failed.' }
} finally { Pop-Location }
