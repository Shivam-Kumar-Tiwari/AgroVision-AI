function Get-CompatiblePython([string]$Executable, [string[]]$Options = @()) {
    if (-not $Executable -or -not (Test-Path -LiteralPath $Executable -PathType Leaf)) { return }
    # A Windows venv stub survives removal of its base interpreter. Execute it to check both.
    $ErrorActionPreference = 'Continue'
    $Check = 'import sys; sys.exit(1) if sys.version_info[:2] not in ((3,11),(3,12)) or sys.maxsize <= 2**32 else print(sys._base_executable)'
    $Base = & $Executable @Options -I -c $Check 2>$null
    if ($LASTEXITCODE -eq 0 -and $Base -and (Test-Path -LiteralPath $Base -PathType Leaf)) { return $Base }
}

function Initialize-ProjectPython([string]$Root, [switch]$Bootstrap) {
    $Python = Join-Path $Root '.venv\Scripts\python.exe'
    if (Get-CompatiblePython $Python) { return }
    if (-not $Bootstrap) { throw 'The project Python environment is unavailable. Run Start_AgroVision.cmd to repair it.' }
    $Local = Join-Path $env:USERPROFILE 'AppData\Local'
    $Launcher = Get-Command py.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    foreach ($Minor in '3.11','3.12') {
        $Tag = $Minor.Replace('.', '')
        foreach ($Installed in @("$Local\Python\pythoncore-$Minor-64\python.exe", "$Local\Programs\Python\Python$Tag\python.exe", "$env:ProgramFiles\Python$Tag\python.exe")) {
            $Base = Get-CompatiblePython $Installed
            if ($Base) { break }
        }
        if (-not $Base -and $Launcher) { $Base = Get-CompatiblePython $Launcher.Source @("-$Minor") }
        if ($Base) { break }
    }
    if (-not $Base) {
        foreach ($Command in Get-Command python.exe -CommandType Application -All -ErrorAction SilentlyContinue) {
            # Skip the Microsoft Store placeholder to avoid launching it during setup.
            if ($Command.Source -like '*\Microsoft\WindowsApps\python.exe') { continue }
            $Base = Get-CompatiblePython $Command.Source
            if ($Base) { break }
        }
    }
    if (-not $Base) { throw 'Install 64-bit Python 3.11 or 3.12 from python.org, then retry.' }
    $Venv = Join-Path $Root '.venv'
    if (Test-Path -LiteralPath $Venv) {
        $Cache = New-Item -ItemType Directory -Path (Join-Path $Root '.cache') -Force
        $Backup = Join-Path $Cache.FullName ("venv-before-repair-" + [guid]::NewGuid().ToString('N'))
        Move-Item -LiteralPath $Venv -Destination $Backup
        Write-Output "Previous Python environment saved at $Backup"
    }
    Write-Output "Creating the project environment with $Base"
    & $Base -I -m venv $Venv
    if ($LASTEXITCODE -ne 0 -or -not (Get-CompatiblePython $Python)) { throw 'Could not create a compatible project virtual environment.' }
}
