# train.ps1 - train DeepShield on the real CIC-IDS-2017 data (Windows PowerShell)
#
# Usage (from the project folder):
#   .\train.ps1                                   # full dataset
#   .\train.ps1 --max-rows-per-class 200000       # any `python -m src.train` option
# Runs .\setup.ps1 first if the virtual environment does not exist yet.

Set-Location -Path $PSScriptRoot
$venvPython = Join-Path $PSScriptRoot "venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    & (Join-Path $PSScriptRoot "setup.ps1")
    if ($LASTEXITCODE -ne 0) { exit 1 }
}

& $venvPython -m src.train @args
$code = $LASTEXITCODE
if ($code -eq 0) {
    Write-Host ""
    Write-Host "Training finished. Start the app with .\run.ps1" -ForegroundColor Green
    Write-Host "To share the trained model: commit the files in models\ (see docs\MODEL_ARTIFACTS.md)." -ForegroundColor Green
} elseif ($code -eq 130) {
    Write-Host "Training interrupted - run .\train.ps1 again to resume from the last finished epoch." -ForegroundColor Yellow
} else {
    Write-Host "Training failed (exit code $code). Read the message above; nothing in models\ was changed." -ForegroundColor Red
}
exit $code
