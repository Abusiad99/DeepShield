# Publishing DeepShield AI (with its trained model) to GitHub

From your local, already-trained project to a published GitHub repository that
anyone can clone and run **without the dataset and without retraining**.

Nothing in this guide happens automatically: you run every command yourself,
and nothing is uploaded before step 15 (`git push`).

All commands are for **Windows PowerShell** and are run **inside your project
folder** (the folder that contains `app.py`). The examples use
`$HOME\Desktop\DeepShield`. If your project is somewhere else, use that
path in step 2.

---

## Part A — What gets uploaded (file-by-file)

### A.1 MUST be uploaded (the project does not work without these)

| Path | Why |
|---|---|
| `models/model.keras` | trained LSTM (architecture + learned weights) |
| `models/model.weights.h5` | learned weights (fallback loader) |
| `models/preprocessing.json` | feature order, medians, clip/log/standardisation fitted on the training data |
| `models/model_manifest.json` | version, classes, threshold, config, test metrics, SHA-256 of the files above |
| `models/consistency_probe.npz` | reference outputs checked at every start |
| `app.py`, `dashboard.py` | web app + API, Streamlit dashboard |
| `src/__init__.py`, `src/alerts.py`, `src/artifacts.py`, `src/cleaning.py`, `src/cloud_api.py`, `src/config.py`, `src/dataset.py`, `src/db.py`, `src/encoding.py`, `src/evaluate.py`, `src/features.py`, `src/live.py`, `src/logging_config.py`, `src/model.py`, `src/pipeline.py`, `src/predict.py`, `src/scaling.py`, `src/sequence_builder.py`, `src/splitting.py`, `src/train.py`, `src/verify_model.py` | application, training and inference code |
| `src/cloud/__init__.py`, `src/cloud/factory.py`, `src/cloud/firestore_service.py`, `src/cloud/interfaces.py`, `src/cloud/null_service.py`, `src/cloud/retry.py` | Firestore integration |
| `templates/index.html`, `templates/result.html`, `static/style.css` | web pages |
| `requirements.txt` | dependencies with tested versions |
| `.gitignore`, `.gitattributes` | keep the dataset/secrets out and keep the model files byte-exact |
| `.env.example` | documented settings **without** values (users copy it to `.env`) |
| `setup.ps1`, `run.ps1` | one-command install / start on Windows |
| `README.md` | installation, running the pretrained model, retraining, updating weights |

### A.2 SHOULD be uploaded (useful, small, no sensitive content)

| Path | Why |
|---|---|
| `outputs/evaluation/evaluation_report.md`, `evaluation_report.json` | the measured test results of the shipped model |
| `outputs/evaluation/per_class_metrics.csv`, `outputs/evaluation/raw_label_detection.csv` | per-class / per-attack-label metrics (aggregate numbers only) |
| `outputs/evaluation/confusion_matrix.png`, `roc_curves.png`, `pr_curves.png` | evaluation plots |
| `outputs/metrics_report.txt` | report shown by the dashboard |
| `outputs/history.csv`, `outputs/training_accuracy.png`, `outputs/training_loss.png` | training curves |
| `outputs/README.md`, `models/README.md` | explain those folders |
| `train.ps1`, `download_dataset.py`, `scripts/enable_git_lfs.ps1`, `scripts/check_github_ready.ps1` | retraining and publishing helpers |
| `requirements-dev.txt`, `requirements-live.txt`, `pytest.ini`, `tests/` (all 25 files) | tests and optional live capture |
| `datasets/CIC-IDS-2017/README.md`, `datasets/CIC-IDS-2017/.gitkeep` | tell users where the dataset goes (no data) |
| `database/.gitkeep`, `logs/.gitkeep` | keep the empty folders the app writes to |
| `docs/` (all 14 files) | guides and course deliverables |
| `test_files/` (12 small hand-made files) | demonstrate upload validation |
| `Dockerfile`, `docker-compose.yml`, `.dockerignore` | Docker route |

Any extra evaluation folders you created with `python -m src.evaluate --csv FILE`
(`outputs/evaluation/csv_<name>/`) contain only metrics and are also uploaded.

### A.3 MUST NOT be uploaded (all blocked by the corrected `.gitignore`)

| Path / pattern | Why |
|---|---|
| `datasets/CIC-IDS-2017/*.csv` and sub-folders (e.g. `MachineLearningCVE/`), anything else in `datasets/` | the CIC-IDS-2017 dataset (~1 GB, files up to 270 MB) |
| `data/` | old dataset location of earlier versions |
| `MachineLearningCSV.zip`, any `*.zip`, `*.7z`, `*.rar`, `*.gz` | dataset archive / packages |
| `outputs/samples/heldout_*.csv` | raw rows copied from the dataset |
| `outputs/confusion_matrix.png`, `outputs/roc_curve.png`, `outputs/precision_recall_curve.png` | duplicates of the plots in `outputs/evaluation/` |
| `*.csv` directly in the project root | e.g. demo excerpts of the dataset |
| `models/checkpoints/`, `models/.staging-*` | temporary training files |
| `models/*.joblib`, `models/*.pkl` | old pre-2026 model files (never loaded; must not be published next to the new model) |
| `.env`, `.env.*` (except `.env.example`) | your passwords, tokens, keys |
| `credentials/`, `*serviceAccount*.json`, `*firestore-key*.json`, `*firebase-credentials*.json`, `*.pem`, `*.key` | cloud credentials |
| `.streamlit/secrets.toml` | Streamlit secrets |
| `database/*.db` | your prediction history |
| `logs/*`, `*.log` | runtime logs (contain local paths) |
| `venv/`, `.venv/`, `env/` | virtual environment (~2.5 GB, machine-specific) |
| `__pycache__/`, `*.pyc`, `.pytest_cache/`, `.mypy_cache/`, `.ruff_cache/`, `.coverage` | caches |
| `*.pcap`, `*.pcapng` | packet captures (private traffic) |
| `.vscode/`, `.idea/`, `Thumbs.db`, `desktop.ini`, `.DS_Store` | editor / OS files |

**Git LFS is not needed.** The weight files depend only on the network
size, not on the dataset: about 0.6 MB each, about 1.4 MB for all five model
files. GitHub's limits are a warning at 50 MB and a hard limit of 100 MB per
file. `scripts/check_github_ready.ps1` tells you if this ever changes.

### A.4 One rule that is essential for the trained model: `models/** -text`

Training on Windows writes `preprocessing.json` and `model_manifest.json` with
Windows (CRLF) line endings, and their SHA-256 checksums are recorded in the
manifest. By default Git converts text files to LF line endings. If it did
that here, everyone who cloned on Linux, macOS or Docker would get *"does not
match the checksum recorded at training time"* and the model would refuse to
load.

The corrected `.gitattributes` contains `models/** -text`, which tells Git to
store these files byte-for-byte. It must be in place **before** the first
`git add`. This was reproduced and the fix tested (see `tests/test_repository_layout.py`).

---

## Part B — Step-by-step commands

### Step 1 — Install Git (once)

Download and install **Git for Windows** from https://git-scm.com/download/win
and keep the default options. It includes Git Credential Manager, which
handles signing in to GitHub. Then open a **new** PowerShell window:

```powershell
git --version
```

### Step 2 — Go to your project folder and check it

```powershell
cd "$HOME\Desktop\DeepShield"
Test-Path .\app.py
Get-ChildItem .\models
```

- `Test-Path .\app.py` must print `True`.
- `Get-ChildItem .\models` must list `model.keras`, `model.weights.h5`,
  `preprocessing.json`, `model_manifest.json`, `consistency_probe.npz` and `README.md`.

### Step 3 — Back up, then apply the publishing update

The update (`DeepShield_GitHub_Patch.zip`) only replaces documentation, Git
settings and helper files, and adds two new files. It contains **no** model
files and **no** dataset files, so it cannot overwrite your trained weights.

Make a safety copy of your trained model and of the files the update replaces:

```powershell
$Backup = "$HOME\Desktop\DeepShield_backup_" + (Get-Date -Format "yyyyMMdd_HHmmss")
New-Item -ItemType Directory -Path $Backup | Out-Null
Copy-Item -Recurse .\models $Backup
Copy-Item -Recurse .\outputs $Backup
Copy-Item .\.gitignore, .\.gitattributes, .\README.md $Backup -ErrorAction SilentlyContinue
"Backup in: $Backup"
```

Apply the update. This assumes the patch is in your Downloads folder:

```powershell
Expand-Archive "$HOME\Downloads\DeepShield_GitHub_Patch.zip" -DestinationPath . -Force
Select-String -Path .\.gitattributes -Pattern "models/\*\* -text"
Test-Path .\src\verify_model.py
Test-Path .\scripts\check_github_ready.ps1
```

- `Select-String` must print a line with `models/** -text`.
- Both `Test-Path` commands must print `True`.

### Step 4 — Check that the trained model works WITHOUT the dataset

```powershell
.\venv\Scripts\python.exe -m src.verify_model
```

It must end with **`MODEL READY - the dataset is not needed to run DeepShield.`**
It also prints the model version, classes and threshold. If it prints
`MODEL NOT USABLE`, follow the "How to fix" line and do not publish yet.

Optional: run the automated tests. This needs `.\setup.ps1 -Dev` once.

```powershell
.\venv\Scripts\python.exe -m pytest -q
```

### Step 5 — Check whether this folder already uses Git

```powershell
Test-Path .\.git
```

**`False`** → normal case. Continue with step 6.

**`True`** → the folder already has a Git history. Look at it:

```powershell
git log --oneline -10
git remote -v
```

- **You have never pushed this history anywhere, or it may contain dataset
  files or secrets:** start a clean history. This deletes only Git's history
  folder `.git`; your files, model and dataset stay where they are.
  ```powershell
  Remove-Item -Recurse -Force .\.git
  ```
  Then continue with step 6.
- **You want to keep that history:** skip `git init` in step 6. The check
  script (step 8) scans every earlier commit and tells you if a dataset or
  secret is in it.

### Step 6 — Create the local repository on branch `main`

```powershell
git init -b main
```

If your Git is older than 2.28 and says `unknown switch 'b'`, run these two commands instead:

```powershell
git init
git symbolic-ref HEAD refs/heads/main
```

### Step 7 — Tell Git who you are (once per computer)

Use the e-mail address of your GitHub account. To keep it private, use the
`...@users.noreply.github.com` address shown at https://github.com/settings/emails.

```powershell
git config --global user.name  "Your Name"
git config --global user.email "your-github-email@example.com"
git config --global --get user.name
git config --global --get user.email
```

### Step 8 — Run the pre-publish check (read-only)

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\check_github_ready.ps1
```

It must end with **`RESULT: READY TO PUBLISH`**. It checks:

- the 5 model files exist and their sizes;
- the byte-exact rule from A.4 is active;
- the full list of files `git add .` would publish, with none from A.3 and every file from A.1 included;
- a secret scan (API keys, bot tokens, private keys, filled-in passwords);
- earlier commits;
- that `src.verify_model` loads the model without the dataset.

If it prints `[FAIL]` lines, fix each one as described, then run it again.

### Step 9 — Stage the files and review them

```powershell
git add .
git status --short | Measure-Object | Select-Object -ExpandProperty Count
git ls-files models
git ls-files outputs
git ls-files datasets
git ls-files | Select-String -Pattern "\.env$|credentials|\.db$|\.log$|\.zip$|venv/|__pycache__|outputs/samples|\.pcap_ISCX\.csv|\.joblib$"
git ls-files --eol models/preprocessing.json models/model_manifest.json
```

What each command must show:

- `git status --short | Measure-Object ...`: the number of staged files (about 120–130).
- `git ls-files models`: exactly the 5 model files plus `models/README.md`.
- `git ls-files outputs`: the evaluation reports and plots, but no `samples/`.
- `git ls-files datasets`: only `.gitkeep` and `README.md`.
- The long `Select-String` command: must print **nothing**.
- `git ls-files --eol ...`: both lines must contain `attr/-text`.

You may see warnings such as `LF will be replaced by CRLF` or
`CRLF will be replaced by LF` for `.csv`, `.md` or `.py` files. They are
normal and harmless. They never appear for `models/` files.

To see every file that will be uploaded: `git ls-files`.

### Step 10 — Run the check again on the staged state

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\check_github_ready.ps1
```

It must again end with `RESULT: READY TO PUBLISH`.

### Step 11 — Create the first commit

Replace `<version>` with the version that `src.verify_model` printed.

```powershell
git commit -m "DeepShield AI: LSTM intrusion detection with trained CIC-IDS-2017 model (<version>)"
git log --oneline -1
```

### Step 12 — Test exactly what others will get (a local clone)

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\check_github_ready.ps1 -CloneTest
```

This clones your commit into a temporary folder that has no dataset and
loads the model there. It must print:

- `[OK] the clone contains no dataset CSVs`
- `[OK] the trained model in the CLONE loads and predicts`
- `RESULT: READY TO PUBLISH`

### Step 13 — Create the GitHub repository (in the browser)

1. Sign in at https://github.com. Click **+** (top right) and choose **New repository**,
   or open https://github.com/new.
2. **Owner:** your account.
3. **Repository name:** `DeepShield` (or `DeepShield-AI`).
4. **Description:** for example "LSTM network intrusion detection trained on CIC-IDS-2017
   (Flask, Streamlit, Firestore)".
5. **Visibility:**
   - **Public** if anyone should be able to clone it.
   - **Private** if only invited people should. They need to be added under
     *Settings → Collaborators*.
6. **Leave all initialisation options OFF:**
   - no README,
   - **.gitignore template: None**,
   - **License: None**.

   Your project already has its own README and .gitignore. Adding them here
   creates a conflicting first commit; this is the most common cause of
   "rejected" pushes.
7. Click **Create repository**.
8. On the next page, copy the **HTTPS** URL, which looks like
   `https://github.com/<your-user>/DeepShield.git`.

A licence can be added later with *Add file → Create new file → `LICENSE`*
and the *Choose a license template* button. If you do that, run `git pull`
before your next push.

### Step 14 — Connect your local repository to GitHub

Replace `<your-user>` with your GitHub user name.

```powershell
git remote add origin https://github.com/<your-user>/DeepShield.git
git remote -v
```

`git remote -v` must show the URL twice (fetch and push).

### Step 15 — Push (this is the actual upload)

```powershell
git branch -M main
git push -u origin main
```

The first time, a **Git Credential Manager** window opens. Choose
**Sign in with your browser**, approve, and the push continues. This is
saved for later pushes.

### Step 16 — Verify the upload

In PowerShell:

```powershell
git status
git log --oneline -1 origin/main
git ls-remote origin
```

- `git status` must say `Your branch is up to date with 'origin/main'`.
- `git log --oneline -1 origin/main` must show the same commit as `git log --oneline -1`.

In the browser, open `https://github.com/<your-user>/DeepShield` and check:

- `models/` shows the 5 model files plus README.
- `outputs/evaluation/` shows the reports and plots.
- `datasets/CIC-IDS-2017/` shows only `README.md` and `.gitkeep`.
- there is **no** `.env`, `venv`, `database/*.db`, `logs/*.log` or `outputs/samples`.
- the README is displayed on the start page.

Then clone from GitHub, exactly like another user would, and test the model
with the Python you already have:

```powershell
$Verify = Join-Path $env:TEMP "DeepShield-verify"
if (Test-Path $Verify) { Remove-Item -Recurse -Force $Verify }
git clone https://github.com/<your-user>/DeepShield.git $Verify
Get-ChildItem "$Verify\datasets\CIC-IDS-2017"
Push-Location $Verify
& "$HOME\Desktop\DeepShield\venv\Scripts\python.exe" -m src.verify_model
Pop-Location
```

- `Get-ChildItem` must show only `README.md` and `.gitkeep`.
- `src.verify_model` must end with `MODEL READY`.

Optional: a full "new computer" test in the clone. It creates its own venv
and takes several minutes. It opens http://localhost:5000; stop it with
Ctrl+C. Then delete the test clone.

```powershell
cd $Verify
powershell -ExecutionPolicy Bypass -File .\setup.ps1
powershell -ExecutionPolicy Bypass -File .\run.ps1
cd "$HOME\Desktop\DeepShield"
Remove-Item -Recurse -Force $Verify
```

**Done.** Anyone can now run:

```powershell
git clone https://github.com/<your-user>/DeepShield.git
cd DeepShield
powershell -ExecutionPolicy Bypass -File .\setup.ps1
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

---

## Part C — Uploading updated model weights after future training

```powershell
cd "$HOME\Desktop\DeepShield"
git pull
powershell -ExecutionPolicy Bypass -File .\train.ps1
.\venv\Scripts\python.exe -m src.verify_model
powershell -ExecutionPolicy Bypass -File .\scripts\check_github_ready.ps1
git add models outputs
git status --short
git commit -m "Retrained DeepShield model <new version>"
git push
```

- `git pull` gets any changes made on GitHub first.
- `train.ps1` must end with `TRAINING SUCCEEDED`; it replaces all 5 model files atomically.
- `src.verify_model` must print `MODEL READY` and the new version.
- `check_github_ready.ps1` must print `READY TO PUBLISH`.
- `git status --short` must show the 5 model files and the reports as modified (`M`).

Rules:

- Always commit all 5 model files together. They are checked against each other.
- Never edit files in `models/` by hand.
- Old versions stay in the Git history. To go back to one:
  `git log --oneline -- models`, then `git checkout <commit> -- models`, then commit.
- Optional: mark the release with a tag:
  `git tag -a model-<version> -m "Model <version>"`, then `git push origin model-<version>`.
- Only if a model file ever exceeds 50 MB: install Git LFS (https://git-lfs.com), run
  `powershell -ExecutionPolicy Bypass -File .\scripts\enable_git_lfs.ps1`, then commit and push.
  Users then need `git lfs install` before cloning, or `git lfs pull` afterwards.

---

## Part D — Common errors and fixes

### Authentication

| Message | Fix |
|---|---|
| `Support for password authentication was removed` | GitHub no longer accepts your account password in Git. Use the browser sign-in (Git Credential Manager, installed with Git for Windows). If no window appears: `git config --global credential.helper manager`, then push again. Alternative: create a token at https://github.com/settings/tokens (classic, scope `repo`) and paste it **as the password**. |
| `remote: Permission to <user>/DeepShield.git denied to <other-user>` / `403` | Git is signed in with another account. Open *Control Panel → Credential Manager → Windows Credentials*, remove `git:https://github.com`, then push again and sign in with the right account. |
| `Repository not found` | Wrong URL, or a private repository with another account signed in. Check with `git remote -v`; fix with `git remote set-url origin https://github.com/<your-user>/DeepShield.git`. |

### Remote and branch problems

| Message | Fix |
|---|---|
| `error: remote origin already exists` | `git remote set-url origin https://github.com/<your-user>/DeepShield.git` |
| `error: src refspec main does not match any` | Nothing has been committed yet, or the branch has another name. Check with `git log --oneline -1` and `git branch`. Commit (step 11), then `git branch -M main` and `git push -u origin main`. |
| `! [rejected] main -> main (fetch first)` or `(non-fast-forward)`, `Updates were rejected because the remote contains work that you do not have locally` | The GitHub repository already has commits, for example because it was created with a README or licence. Merge them, then push: `git pull origin main --allow-unrelated-histories --no-rebase --no-edit`, then `git push -u origin main`. If Git reports a conflict in `README.md` or `.gitignore`: `git checkout --ours README.md .gitignore`, then `git add README.md .gitignore`, `git commit --no-edit`, `git push -u origin main` (this keeps your versions). **Do not** use `git push --force` unless you deliberately want to delete what is on GitHub. |
| `fatal: not a git repository` | You are not in the project folder: `cd "$HOME\Desktop\DeepShield"`. |
| `detected dubious ownership in repository` | The folder belongs to another Windows user (for example it was copied from a USB drive). Run `git config --global --add safe.directory "$((Get-Location).Path -replace '\\','/')"`. |

### Large files and things that must not be uploaded

| Message | Fix |
|---|---|
| `remote: error: GH001: Large files detected ... exceeds GitHub's file size limit of 100.00 MB` | A large file (almost always a dataset CSV or zip) is in a commit. The push was refused, so nothing was uploaded. Remove it **from the commits**, not just from the folder. **First push of a new repository (simplest):** `Remove-Item -Recurse -Force .\.git`, then repeat steps 6–15 with the corrected `.gitignore` in place. **Later push:** `git log --oneline origin/main..HEAD` lists the commits not yet uploaded. `git reset --soft origin/main` undoes them while keeping your files. Then `git rm -r --cached <large file or folder>`, `git commit -m "..."`, `git push`. |
| `warning: File ... is 5x.xx MB; this is larger than GitHub's recommended maximum of 50.00 MB` | The push worked, but use Git LFS for that file (Part C). |
| A dataset file, `.env`, a key or a database **was pushed** | Treat every password, token or key in it as leaked: **revoke it first** (new Gmail App Password; new Telegram token via @BotFather; delete the Firebase/Google service-account key). Then stop tracking: `git rm -r --cached <path>`, commit, push. Deleting it in a new commit does not remove it from the history. To purge the history, use `git filter-repo --path <path> --invert-paths` (see GitHub's guide "Removing sensitive data from a repository"), or delete and recreate the GitHub repository and push a clean history (Part B from step 5). |
| `error: RPC failed; HTTP 408` / `curl 92 HTTP/2 stream ... was not closed cleanly` / `the remote end hung up unexpectedly` | Usually an unstable connection or a very large push. Check that nothing large is staged (`check_github_ready.ps1`), then retry. If it persists: `git config --global http.version HTTP/1.1`, then push again. |

### After cloning

| Message | Fix |
|---|---|
| `preprocessing.json does not match the checksum recorded at training time` on a clone | The model files were committed **before** `models/** -text` was in `.gitattributes`, so Git changed their line endings. On the training computer (where `src.verify_model` still prints `MODEL READY`): make sure the corrected `.gitattributes` is there, then run `git rm -r --cached models`, `git add models`, `git commit -m "Store model files byte-exact"`, `git push`. Clone again. |
| `Trained model files are Git LFS pointer files` | The repository uses LFS: `git lfs install`, then `git lfs pull`. |
| `Trained model is incomplete; missing file(s) ...` | One of the 5 files was not committed. Run `git ls-files models` on the training computer, then `git add models`, commit, push. |
| `Filename too long` while cloning | `git config --global core.longpaths true`, or clone into a shorter path such as `C:\src`. |
| `cannot be loaded with the installed TensorFlow/Keras` | Install Python 3.11 or 3.12 (64-bit) and run `.\setup.ps1`. |

### Harmless messages

- `warning: in the working copy of '...csv', LF will be replaced by CRLF the next time Git touches it`,
  and the same message with `CRLF will be replaced by LF`: normal line-ending
  handling for text files. It never applies to `models/`.
- `hint: Using 'master' as the name for the initial branch`: run `git branch -M main` (step 15 does this).
