# run.ps1 - start the DeepShield web app on Windows PowerShell
#
# Usage (from the project folder):  .\run.ps1
# If PowerShell refuses to run scripts:  powershell -ExecutionPolicy Bypass -File .\run.ps1
#
# Runs .\setup.ps1 first if needed. The app loads and verifies the trained
# model in models\ on start-up; if there is none, it starts anyway and shows
# "No trained model" until you run .\train.ps1 (it never predicts with an
# untrained model).

Set-Location -Path $PSScriptRoot
Write-Host "== DeepShield - Launch ==" -ForegroundColor Cyan
$venvPython = Join-Path $PSScriptRoot "venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    & (Join-Path $PSScriptRoot "setup.ps1")
    if ($LASTEXITCODE -ne 0) { exit 1 }
}

if (-not (Test-Path "models\model_manifest.json")) {
    Write-Host "No trained model in models\ yet - the app will start but cannot make predictions." -ForegroundColor Yellow
    Write-Host "Put the CIC-IDS-2017 CSVs in datasets\CIC-IDS-2017\ and run .\train.ps1" -ForegroundColor Yellow
}

Write-Host "Starting the app at http://localhost:5000  (press Ctrl+C to stop)" -ForegroundColor Green
& $venvPython app.py
