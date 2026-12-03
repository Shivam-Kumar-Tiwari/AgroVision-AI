param([ValidateSet('mobilenetv2','custom_cnn','resnet50')][string]$Model)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    if ($Model) { & '.\.venv\Scripts\python.exe' -m backend.app.benchmark --model $Model }
    else { & '.\.venv\Scripts\python.exe' -m backend.app.benchmark }
} finally { Pop-Location }
