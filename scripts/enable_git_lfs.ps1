# enable_git_lfs.ps1 - store large trained model files with Git LFS.
#
# Only needed if a model file in models\ is larger than ~50 MB (GitHub warns
# at 50 MB and rejects files over 100 MB). The default DeepShield model is
# about 1-2 MB and does NOT need LFS.
#
# Usage (from the project folder, after installing Git LFS from https://git-lfs.com):
#   powershell -ExecutionPolicy Bypass -File .\scripts\enable_git_lfs.ps1

Set-Location -Path (Join-Path $PSScriptRoot "..")

if (-not (Get-Command git-lfs -ErrorAction SilentlyContinue)) {
    Write-Host "Git LFS is not installed. Install it from https://git-lfs.com and run this script again." -ForegroundColor Red
    exit 1
}

git lfs install
git lfs track "models/*.keras"
git lfs track "models/*.h5"
git lfs track "models/*.npz"
git add .gitattributes

# Re-add the model files so they are stored as LFS objects.
git rm --cached -r --quiet models 2>$null
git add models
Write-Host ""
Write-Host "Git LFS now tracks models\*.keras, *.h5 and *.npz." -ForegroundColor Green
Write-Host "Commit and push as usual:  git commit -m `"Store model files with Git LFS`"; git push" -ForegroundColor Green
Write-Host "Anyone cloning must have Git LFS installed (or run 'git lfs pull' after cloning)." -ForegroundColor Yellow
