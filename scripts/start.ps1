param([ValidateRange(1024,65525)][int]$Port = 8000, [switch]$Bootstrap, [switch]$OpenBrowser)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath (Join-Path $Root 'frontend\dist\index.html'))) { throw 'Build the frontend before starting the app.' }
. (Join-Path $PSScriptRoot 'python_environment.ps1')
Initialize-ProjectPython -Root $Root -Bootstrap:$Bootstrap
if ($Bootstrap) {
    $BootstrapScript = Join-Path $PSScriptRoot 'bootstrap_dependencies.py'
    # Keep native stderr outside PowerShell's error stream, including pip warnings on Windows PowerShell 5.1.
    $Setup = Start-Process -FilePath $Python -ArgumentList ('"{0}"' -f $BootstrapScript) -WorkingDirectory $Root -NoNewWindow -Wait -PassThru
    if ($Setup.ExitCode -ne 0) { throw "Backend dependency setup failed (exit code $($Setup.ExitCode))." }
}
$StartPort = $Port
for (; $Port -lt ($StartPort + 10); $Port++) {
    $Probe = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, $Port)
    try { $Probe.Start(); break }
    catch { Write-Output "Port $Port is occupied." }
    finally { $Probe.Stop() }
}
if ($Port -ge ($StartPort + 10)) { throw 'No free port in the next ten ports.' }
Write-Output "AgroVision AI  http://127.0.0.1:$Port/"
Write-Output "API docs       http://127.0.0.1:$Port/docs"
if ($OpenBrowser) {
    $BrowserJob = Start-Job -ArgumentList $Port -ScriptBlock {
        param($AppPort)
        $Url = "http://127.0.0.1:$AppPort"
        for ($i = 0; $i -lt 30; $i++) {
            try {
                Invoke-WebRequest "$Url/api/health" -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop | Out-Null
                Start-Process "$Url/"
                return
            } catch { Start-Sleep -Milliseconds 500 }
        }
    }
}
Push-Location $Root
try { & $Python -m uvicorn backend.app.main:app --host 127.0.0.1 --port $Port }
finally { Pop-Location }
