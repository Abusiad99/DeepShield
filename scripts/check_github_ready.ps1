# check_github_ready.ps1 - read-only pre-publish check for DeepShield.
#
# Run from the project folder AFTER `git init` and BEFORE `git commit`:
#   powershell -ExecutionPolicy Bypass -File .\scripts\check_github_ready.ps1
# After the first commit you can also test a fresh local clone:
#   powershell -ExecutionPolicy Bypass -File .\scripts\check_github_ready.ps1 -CloneTest
#
# It never changes, stages, commits, deletes or uploads anything. It lists
# exactly what `git add .` would publish and fails if the trained model is
# incomplete or unusable, if dataset files / secrets / local databases / caches
# would be published (also in earlier commits), or if a file is too large.
#
# NOTE: plain ASCII on purpose, so Windows PowerShell 5.1 reads it correctly.

param([switch]$CloneTest)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$script:Fails = 0
$script:Warns = 0
function Ok($m)   { Write-Host "  [OK]   $m" -ForegroundColor Green }
function Info($m) { Write-Host "  [INFO] $m" }
function Warn($m) { Write-Host "  [WARN] $m" -ForegroundColor Yellow; $script:Warns++ }
function Fail($m) { Write-Host "  [FAIL] $m" -ForegroundColor Red; $script:Fails++ }
function Section($t) { Write-Host ""; Write-Host "== $t" -ForegroundColor Cyan }

$ModelFiles = @("model.keras", "model.weights.h5", "preprocessing.json", "model_manifest.json", "consistency_probe.npz")

# Paths that must never be published (regular expressions on repo paths with "/").
$Forbidden = @(
    @{ re = '(^|/)\.env$';                                    why = "local settings / passwords (.env)" },
    @{ re = '(^|/)\.env\.(?!example$)[^/]*$';                 why = "local settings file" },
    @{ re = '(^|/)credentials/';                              why = "credentials folder" },
    @{ re = '(serviceAccount|service-account|firebase-credentials|firestore-key)[^/]*\.json$'; why = "cloud service-account key" },
    @{ re = '\.(pem|key|p12|pfx)$';                           why = "private key / certificate" },
    @{ re = '\.(db|sqlite|sqlite3|db-journal)$';              why = "local database (prediction history)" },
    @{ re = '\.log$';                                         why = "log file" },
    @{ re = '\.(zip|7z|rar|gz)$';                             why = "archive (dataset or package)" },
    @{ re = '\.(pcap|pcapng)$';                               why = "packet capture" },
    @{ re = '\.(pkl|pickle|joblib|parquet|feather)$';         why = "pickled / binary data file" },
    @{ re = '^datasets/(?!CIC-IDS-2017/(README\.md|\.gitkeep)$)'; why = "dataset file" },
    @{ re = '^data/';                                         why = "old dataset folder" },
    @{ re = '\.pcap_ISCX\.csv$';                              why = "CIC-IDS-2017 dataset CSV" },
    @{ re = '^outputs/samples/';                              why = "raw dataset rows (held-out samples)" },
    @{ re = '^models/(checkpoints|\.staging)';                why = "training scratch files" },
    @{ re = '(^|/)(venv|\.venv|env)/';                        why = "virtual environment" },
    @{ re = '(^|/)(__pycache__|\.pytest_cache|\.mypy_cache|\.ruff_cache)/'; why = "cache" },
    @{ re = '\.py[cod]$';                                     why = "compiled Python" },
    @{ re = '(^|/)(\.vscode|\.idea)/';                        why = "editor settings" },
    @{ re = '\.streamlit/secrets\.toml$';                     why = "Streamlit secrets" }
)

# Secret patterns searched inside text files that would be published.
$SecretPatterns = @(
    @{ re = 'AIza[0-9A-Za-z_\-]{35}';                         why = "Google API key" },
    @{ re = '"private_key"\s*:\s*"-----BEGIN';                why = "service-account private key" },
    @{ re = '-----BEGIN [A-Z ]*PRIVATE KEY-----';             why = "private key" },
    @{ re = '\b[0-9]{8,10}:[A-Za-z0-9_\-]{35}\b';             why = "Telegram bot token" },
    @{ re = '\bghp_[A-Za-z0-9]{36}\b|\bgithub_pat_[A-Za-z0-9_]{40,}'; why = "GitHub token" },
    @{ re = '\bAKIA[0-9A-Z]{16}\b';                           why = "AWS access key" },
    @{ re = '\bxox[baprs]-[A-Za-z0-9\-]{10,}';                why = "Slack token" },
    @{ re = '^\s*(EMAIL_PASSWORD|TELEGRAM_BOT_TOKEN|SECRET_KEY)=\S+'; why = "filled-in secret setting (.env style)" }
)
$TextExt = @(".py", ".md", ".txt", ".json", ".yml", ".yaml", ".toml", ".ini", ".cfg", ".ps1", ".html", ".css", ".js", ".example", ".env", ".csv", ".sh")

function Test-Forbidden([string]$p) {
    foreach ($f in $Forbidden) { if ($p -match $f.re) { return $f.why } }
    return $null
}

Write-Host "DeepShield - GitHub publishing check (read-only)" -ForegroundColor Cyan
Write-Host "Project folder: $Root"

# ---------------------------------------------------------------- prerequisites
Section "1. Prerequisites"
if (-not (Test-Path (Join-Path $Root "app.py"))) { Fail "app.py not found - run this script from the DeepShield folder."; exit 1 }
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Fail "Git is not installed (https://git-scm.com/download/win)."; exit 1 }
Ok ("Git found: " + (git --version))
if (-not (Test-Path (Join-Path $Root ".git"))) {
    Fail "This folder is not a Git repository yet. Run:  git init   then run this script again."
    exit 1
}
Ok "Git repository initialised"
$Py = Join-Path $Root "venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { $Py = $cmd.Source; Warn "venv not found - using $Py" } else { Fail "Python not found (run .\setup.ps1)."; $Py = $null }
} else { Ok "Python: $Py" }

# ---------------------------------------------------------------- trained model
Section "2. Trained model files in models\"
foreach ($n in $ModelFiles) {
    $p = Join-Path $Root "models\$n"
    if (Test-Path $p) {
        $mb = [math]::Round((Get-Item $p).Length / 1MB, 2)
        if ($mb -ge 100)    { Fail "$n is $mb MB - GitHub rejects files over 100 MB. Run scripts\enable_git_lfs.ps1 first." }
        elseif ($mb -ge 50) { Warn "$n is $mb MB - use Git LFS (scripts\enable_git_lfs.ps1)." }
        else                { Ok "$n ($mb MB)" }
    } else { Fail "models\$n is missing - the published model would be incomplete." }
}
$old = Get-ChildItem (Join-Path $Root "models") -File -ErrorAction SilentlyContinue | Where-Object { $_.Extension -in ".joblib", ".pkl" }
foreach ($o in $old) { Info "models\$($o.Name) is an OLD-format file; it is git-ignored and will not be published (you may delete it)." }
if (Test-Path (Join-Path $Root "models\checkpoints")) { Info "models\checkpoints exists (git-ignored; an unfinished training run left it)." }

# ---------------------------------------------------------------- line endings
Section "3. Byte-exact model files (.gitattributes)"
$attr = git check-attr text -- models/preprocessing.json models/model_manifest.json 2>$null
if (($attr | Where-Object { $_ -match ': text: unset$' }).Count -eq 2) {
    Ok "models/** is stored byte-exact (no line-ending conversion)"
} else {
    Fail "models/** is not marked '-text' in .gitattributes - clones on Linux/macOS would fail the checksum check. Use the corrected .gitattributes."
}
$eol = git ls-files --eol -- models/preprocessing.json models/model_manifest.json 2>$null
foreach ($line in $eol) {
    if ($line -match 'i/lf' -and $line -match 'w/crlf') {
        Fail "A model file was already staged WITH line-ending conversion: $line`n         Fix:  git rm -r --cached models   then   git add models"
    }
}

# ---------------------------------------------------------------- what would be published
Section "4. Files that would be published (tracked + 'git add .')"
$files = @(git -c core.quotepath=off ls-files --cached --others --exclude-standard) | Sort-Object -Unique
$files = @($files | Where-Object { $_ -and (Test-Path -LiteralPath (Join-Path $Root $_)) })
$totalBytes = 0
$bad = @()
foreach ($f in $files) {
    $full = Join-Path $Root $f
    $len = (Get-Item -Force -LiteralPath $full).Length
    $totalBytes += $len
    $why = Test-Forbidden $f
    if ($why) { $bad += "$f  <- $why" }
    if ($len -ge 100MB) { Fail "$f is $([math]::Round($len/1MB,1)) MB (GitHub limit 100 MB)" }
    elseif ($len -ge 50MB) { Warn "$f is $([math]::Round($len/1MB,1)) MB (consider Git LFS)" }
    if ($f -match '\.csv$' -and $len -ge 5MB) { $bad += "$f  <- large CSV ($([math]::Round($len/1MB,1)) MB) - probably dataset content" }
}
Info ("{0} files, {1:N2} MB in total" -f $files.Count, ($totalBytes / 1MB))
if ($bad.Count -eq 0) { Ok "no dataset, secrets, databases, logs, caches or virtual environments" }
else { foreach ($b in $bad) { Fail "would be published: $b" }
       Write-Host "         Fix: make sure the corrected .gitignore is in place; if the file is already tracked:  git rm --cached `"<path>`"" }

$required = @("app.py", "dashboard.py", "requirements.txt", "README.md", ".gitignore", ".gitattributes", ".env.example",
              "src/train.py", "src/predict.py", "src/artifacts.py", "src/verify_model.py", "templates/index.html",
              "setup.ps1", "run.ps1", "train.ps1", "datasets/CIC-IDS-2017/README.md") + ($ModelFiles | ForEach-Object { "models/$_" })
$missing = @($required | Where-Object { $files -notcontains $_ })
if ($missing.Count -eq 0) { Ok "all required source files and the 5 model files are included" }
else { foreach ($m in $missing) { Fail "required file NOT included: $m (missing on disk or git-ignored)" } }

foreach ($r in @("outputs/evaluation/evaluation_report.md", "outputs/metrics_report.txt")) {
    if ($files -contains $r) { Ok "evaluation report included: $r" } else { Warn "evaluation report not found: $r" }
}

# ---------------------------------------------------------------- secrets in content
Section "5. Secret scan of the files that would be published"
$hits = 0
foreach ($f in $files) {
    $ext = [IO.Path]::GetExtension($f).ToLower()
    if ($TextExt -notcontains $ext -and $f -notmatch '\.env\.example$') { continue }
    $full = Join-Path $Root $f
    if ((Get-Item -Force -LiteralPath $full).Length -gt 5MB) { continue }
    foreach ($s in $SecretPatterns) {
        $m = Select-String -LiteralPath $full -Pattern $s.re -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($m) { Fail "$($s.why) in $f (line $($m.LineNumber))"; $hits++ }
    }
}
if ($hits -eq 0) { Ok "no API keys, tokens, private keys or filled-in passwords found" }

# ---------------------------------------------------------------- history
Section "6. Earlier commits (Git history)"
git rev-parse --verify HEAD 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {
    Ok "no commits yet - nothing in the history to check"
} else {
    $hist = @(git -c core.quotepath=off log --all --name-only --format= 2>$null) | Where-Object { $_ } | Sort-Object -Unique
    $hbad = @()
    foreach ($h in $hist) { $why = Test-Forbidden $h; if ($why) { $hbad += "$h  <- $why" } }
    if ($hbad.Count -eq 0) { Ok "no forbidden files in any earlier commit ($($hist.Count) paths checked)" }
    else {
        foreach ($b in $hbad) { Fail "in an earlier commit: $b" }
        Write-Host "         These would be uploaded with the history even if deleted now. Easiest fix if you have"
        Write-Host "         NOT pushed yet: delete the .git folder and start again with  git init  (see the guide)."
    }
}

# ---------------------------------------------------------------- model loads without dataset
Section "7. The model loads and predicts WITHOUT the dataset"
if ($Py) {
    $env:DATA_DIR = Join-Path $env:TEMP "deepshield-no-dataset"
    & $Py -m src.verify_model
    if ($LASTEXITCODE -eq 0) { Ok "src.verify_model: MODEL READY" } else { Fail "src.verify_model failed (see the message above)" }
    Remove-Item Env:DATA_DIR -ErrorAction SilentlyContinue
}

# ---------------------------------------------------------------- clone test
if ($CloneTest) {
    Section "8. Fresh clone of the last commit (what GitHub users will get)"
    git rev-parse --verify HEAD 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) { Fail "no commit yet - commit first, then use -CloneTest" }
    else {
        $tmp = Join-Path $env:TEMP ("deepshield-clone-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
        git clone --quiet --no-hardlinks "$Root" "$tmp" 2>$null
        if (-not (Test-Path (Join-Path $tmp "app.py"))) { Fail "local clone failed" }
        else {
            $csv = @(Get-ChildItem (Join-Path $tmp "datasets") -Recurse -Filter *.csv -ErrorAction SilentlyContinue)
            if ($csv.Count -eq 0) { Ok "the clone contains no dataset CSVs" } else { Fail "the clone contains dataset CSVs" }
            Push-Location $tmp
            & $Py -m src.verify_model
            $rc = $LASTEXITCODE
            Pop-Location
            if ($rc -eq 0) { Ok "the trained model in the CLONE loads and predicts" } else { Fail "the model in the clone does not load (see above)" }
        }
        Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
    }
}

# ---------------------------------------------------------------- summary
Write-Host ""
if ($script:Fails -eq 0) {
    Write-Host "RESULT: READY TO PUBLISH ($($script:Warns) warning(s)). Nothing was changed or uploaded." -ForegroundColor Green
    exit 0
} else {
    Write-Host "RESULT: NOT READY - $($script:Fails) problem(s) above must be fixed first. Nothing was changed or uploaded." -ForegroundColor Red
    exit 1
}
