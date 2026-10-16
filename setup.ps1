# setup.ps1 - one-time setup of DeepShield on Windows PowerShell
#
# Usage (from the project folder):
#   .\setup.ps1          # app + training dependencies
#   .\setup.ps1 -Live    # also the optional live-capture packages (scapy, cicflowmeter)
#   .\setup.ps1 -Dev     # also pytest (to run the automated tests)
# If PowerShell blocks scripts:  powershell -ExecutionPolicy Bypass -File .\setup.ps1
#
# NOTE: plain ASCII on purpose, so Windows PowerShell 5.1 reads it correctly.

param([switch]$Live, [switch]$Dev)

Set-Location -Path $PSScriptRoot
Write-Host "== DeepShield - setup ==" -ForegroundColor Cyan

function Get-PythonVersion([string[]]$Command) {
    $exe = $Command[0]
    $extra = @($Command | Select-Object -Skip 1)
    if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { return $null }
    $ver = & $exe @extra -c "import sys, struct; print('%d.%d-%d' % (sys.version_info[0], sys.version_info[1], struct.calcsize('P') * 8))" 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $ver) { return $null }
    return "$ver".Trim()
}

$supported = @("3.11-64", "3.12-64")
$venvPython = Join-Path $PSScriptRoot "venv\Scripts\python.exe"

if (Test-Path $venvPython) {
    $venvVer = Get-PythonVersion @($venvPython)
    if (-not ($supported -contains $venvVer)) {
        Write-Host "ERROR: the existing 'venv' folder uses Python $venvVer, which is not supported." -ForegroundColor Red
        Write-Host "Delete the 'venv' folder and run .\setup.ps1 again." -ForegroundColor Red
        exit 1
    }
} else {
    $python = $null
    foreach ($candidate in @("py -3.11", "py -3.12", "python", "python3")) {
        $parts = $candidate.Split(" ")
        $ver = Get-PythonVersion $parts
        if ($ver -and ($supported -contains $ver)) { $python = $parts; Write-Host "Using Python $ver ($candidate)" -ForegroundColor Green; break }
    }
    if (-not $python) {
        Write-Host "ERROR: Python 3.11 or 3.12 (64-bit) was not found." -ForegroundColor Red
        Write-Host "Install Python 3.11 from https://www.python.org/downloads/windows/ (tick 'Add python.exe to PATH')," -ForegroundColor Red
        Write-Host "then open a NEW PowerShell window and run .\setup.ps1 again." -ForegroundColor Red
        exit 1
    }
    Write-Host "Creating a virtual environment in .\venv ..." -ForegroundColor Yellow
    $pyExe = $python[0]
    $pyExtra = @($python | Select-Object -Skip 1)
    & $pyExe @pyExtra -m venv venv
    if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: could not create the virtual environment." -ForegroundColor Red; exit 1 }
}

$req = "requirements.txt"
if ($Live) { $req = "requirements-live.txt" }
Write-Host "Installing packages from $req (first run: several minutes)..." -ForegroundColor Yellow
& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r $req
if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: package installation failed (see messages above)." -ForegroundColor Red; exit 1 }
if ($Dev) {
    & $venvPython -m pip install -r requirements-dev.txt
    if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: installing test packages failed." -ForegroundColor Red; exit 1 }
}

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example." -ForegroundColor Yellow
}

& $venvPython -c "import tensorflow as tf, keras; print('TensorFlow', tf.__version__, '/ Keras', keras.__version__)"
Write-Host ""
Write-Host "Setup complete. Next steps:" -ForegroundColor Green
Write-Host "  1. Copy the CIC-IDS-2017 CSV files into datasets\CIC-IDS-2017\  (see the README there)"
Write-Host "  2. .\train.ps1     (train once; saves the model to models\)"
Write-Host "  3. .\run.ps1       (start the web app on http://localhost:5000)"
