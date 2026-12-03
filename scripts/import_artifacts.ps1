param([Parameter(Mandatory)][string]$Archive)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Source = (Resolve-Path -LiteralPath $Archive).Path
Push-Location $Root
try {
    & '.\.venv\Scripts\python.exe' -m backend.app.import_bundle $Source
    if ($LASTEXITCODE -ne 0) { throw "Artifact import failed (exit code $LASTEXITCODE)." }
}
finally { Pop-Location }
