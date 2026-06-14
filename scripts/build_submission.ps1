# ============================================================================
# build_submission.ps1
#
# Packages the Reelvana project into a clean ZIP for course submission.
# Uses an explicit whitelist (Copy → Compress) — anything not on the list
# is excluded. Safer than rely-on-exclude patterns for a one-shot script.
#
# Usage (from project root):
#   powershell -ExecutionPolicy Bypass -File scripts\build_submission.ps1
#
# Output:
#   reelvana_final.zip   (project root, ~30–40 MB)
# ============================================================================

$ErrorActionPreference = "Stop"

# Resolve project root from script location (scripts/ is one level down).
$scriptDir   = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = Split-Path -Parent $scriptDir
Set-Location $projectRoot

Write-Host ""
Write-Host "=== Reelvana submission builder ===" -ForegroundColor Cyan
Write-Host "Project root: $projectRoot"
Write-Host ""

# ---- Step 1: sanity check we're in the right place -------------------------
if (-not (Test-Path "README.md") -or -not (Test-Path "app.py")) {
    Write-Host "ERROR: README.md or app.py not found in $projectRoot" -ForegroundColor Red
    Write-Host "Are you running from the project root?"
    exit 1
}

# ---- Step 2: warn if the team report isn't in docs/ yet --------------------
$reportFiles = @(Get-ChildItem -Path "docs" -File -ErrorAction SilentlyContinue |
                 Where-Object { $_.Name -match "(?i)report" -and $_.Extension -match "\.(pdf|docx)$" })
if ($reportFiles.Count -eq 0) {
    Write-Host "WARNING: No *Report*.pdf or *Report*.docx found in docs/" -ForegroundColor Yellow
    Write-Host "         The final submission needs a report with each member's contribution."
    Write-Host "         You can re-run this script after dropping the report into docs/."
    Write-Host ""
} else {
    Write-Host "Found report file(s) in docs/:" -ForegroundColor Green
    $reportFiles | ForEach-Object { Write-Host "  - $($_.Name) ($([math]::Round($_.Length/1KB,1)) KB)" }
    Write-Host ""
}

# ---- Step 3: clean previous build artifacts --------------------------------
$buildDir   = Join-Path $projectRoot "build"
$stageDir   = Join-Path $buildDir   "reelvana_final"
$outputZip  = Join-Path $projectRoot "reelvana_final.zip"

if (Test-Path $buildDir)  { Write-Host "Cleaning previous build/ ..."; Remove-Item $buildDir  -Recurse -Force }
if (Test-Path $outputZip) { Write-Host "Removing previous $outputZip ..."; Remove-Item $outputZip -Force }

New-Item -ItemType Directory -Path $stageDir -Force | Out-Null

# ---- Step 4: copy whitelist into staging directory -------------------------
Write-Host "Copying files into staging directory..." -ForegroundColor Cyan

# Top-level files
$topFiles = @(
    "app.py",
    "analysis.py",
    "data_loader.py",
    "config.py",
    "requirements.txt",
    "README.md",
    ".gitignore"
)
foreach ($f in $topFiles) {
    if (Test-Path $f) {
        Copy-Item $f $stageDir
    } else {
        Write-Host "  (skipped, not found: $f)" -ForegroundColor DarkGray
    }
}

# Helper: recursive copy of a directory while skipping __pycache__ folders.
function Copy-DirNoCache {
    param([string]$Source, [string]$DestParent)
    if (-not (Test-Path $Source)) {
        Write-Host "  (skipped, not found: $Source)" -ForegroundColor DarkGray
        return
    }
    $destPath = Join-Path $DestParent (Split-Path $Source -Leaf)
    New-Item -ItemType Directory -Path $destPath -Force | Out-Null
    Get-ChildItem -Path $Source -Recurse -Force |
        Where-Object {
            $rel = $_.FullName.Substring((Resolve-Path $Source).Path.Length)
            $rel -notmatch "__pycache__" -and
            $_.Name -notlike "*.pyc"
        } |
        ForEach-Object {
            $rel    = $_.FullName.Substring((Resolve-Path $Source).Path.Length).TrimStart('\','/')
            $target = Join-Path $destPath $rel
            if ($_.PSIsContainer) {
                if (-not (Test-Path $target)) { New-Item -ItemType Directory -Path $target -Force | Out-Null }
            } else {
                $targetDir = Split-Path $target -Parent
                if (-not (Test-Path $targetDir)) { New-Item -ItemType Directory -Path $targetDir -Force | Out-Null }
                Copy-Item $_.FullName $target -Force
            }
        }
}

# Full directories (recursive, minus __pycache__)
Copy-DirNoCache -Source (Join-Path $projectRoot "recommenders") -DestParent $stageDir
Copy-DirNoCache -Source (Join-Path $projectRoot "templates")    -DestParent $stageDir
Copy-DirNoCache -Source (Join-Path $projectRoot "scripts")      -DestParent $stageDir
Copy-DirNoCache -Source (Join-Path $projectRoot "notebooks")    -DestParent $stageDir
Copy-DirNoCache -Source (Join-Path $projectRoot "docs")         -DestParent $stageDir
Copy-DirNoCache -Source (Join-Path $projectRoot "legacy")       -DestParent $stageDir

# static/ — selective: only stylesheets, scripts, no posters/
$staticDest = Join-Path $stageDir "static"
New-Item -ItemType Directory -Path $staticDest -Force | Out-Null
$staticFiles = @("style.css", "script.js", "user_profile.js", "favorites.js")
foreach ($f in $staticFiles) {
    $src = Join-Path $projectRoot "static\$f"
    if (Test-Path $src) { Copy-Item $src $staticDest } else { Write-Host "  (skipped, not found: static/$f)" -ForegroundColor DarkGray }
}

# data/processed/ — all CSVs + reports
$dataProcDest = Join-Path $stageDir "data\processed"
New-Item -ItemType Directory -Path $dataProcDest -Force | Out-Null
$processedFiles = @(
    "movies_final_clean.csv",
    "ratings_clean.csv",
    "data_quality_report.txt",
    "Data Cleaning Pipeline.txt"
)
foreach ($f in $processedFiles) {
    $src = Join-Path $projectRoot "data\processed\$f"
    if (Test-Path $src) { Copy-Item $src $dataProcDest }
}

# data/raw/ — only the cleaning code + the runtime-required links.csv
$dataRawDest = Join-Path $stageDir "data\raw"
New-Item -ItemType Directory -Path $dataRawDest -Force | Out-Null
$rawFiles = @("preprocess.py", "links.csv")
foreach ($f in $rawFiles) {
    $src = Join-Path $projectRoot "data\raw\$f"
    if (Test-Path $src) {
        Copy-Item $src $dataRawDest
    } else {
        Write-Host "  WARNING: data/raw/$f not found — V2A recommender may fail at runtime" -ForegroundColor Yellow
    }
}

# Strip notebooks/team_research/*.csv if it exists (gitignore parity)
$teamResearchDir = Join-Path $stageDir "notebooks\team_research"
if (Test-Path $teamResearchDir) {
    Get-ChildItem -Path $teamResearchDir -Filter *.csv -Recurse | Remove-Item -Force -ErrorAction SilentlyContinue
}

# Strip any *.pkl that may have snuck in
Get-ChildItem -Path $stageDir -Filter *.pkl -Recurse -ErrorAction SilentlyContinue | Remove-Item -Force

Write-Host "Staging complete." -ForegroundColor Green
Write-Host ""

# ---- Step 5: compress ------------------------------------------------------
# Use Python's zipfile module rather than Compress-Archive. The native cmdlet
# memory-maps source files and fails with "user-mapped section open" when
# Windows Search / antivirus / Office is touching anything in the tree.
# Python's zipfile uses plain file I/O and handles this gracefully.
Write-Host "Compressing staged content into reelvana_final.zip..." -ForegroundColor Cyan

$pyZipScript = @"
import os, sys, zipfile
src = sys.argv[1]
dst = sys.argv[2]
with zipfile.ZipFile(dst, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
    for root, dirs, files in os.walk(src):
        for f in files:
            full = os.path.join(root, f)
            # arcname keeps the top-level reelvana_final/ folder inside the zip
            arc = os.path.relpath(full, os.path.dirname(src))
            zf.write(full, arc)
print('OK')
"@

$pyZipFile = Join-Path $env:TEMP "reelvana_zip_helper.py"
$pyZipScript | Out-File -FilePath $pyZipFile -Encoding utf8 -Force

& python $pyZipFile $stageDir $outputZip
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: zip helper failed (exit code $LASTEXITCODE)" -ForegroundColor Red
    exit 1
}
Remove-Item $pyZipFile -Force -ErrorAction SilentlyContinue

# ---- Step 6: report --------------------------------------------------------
$zipInfo = Get-Item $outputZip
$zipSizeMB = [math]::Round($zipInfo.Length / 1MB, 2)

$fileCount = (Get-ChildItem -Path $stageDir -Recurse -File).Count
$dirSize   = (Get-ChildItem -Path $stageDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
$dirSizeMB = [math]::Round($dirSize / 1MB, 2)

Write-Host ""
Write-Host "=== Build complete ===" -ForegroundColor Green
Write-Host "Output:       $outputZip"
Write-Host "ZIP size:     $zipSizeMB MB"
Write-Host "Uncompressed: $dirSizeMB MB across $fileCount files"
Write-Host ""

# Show a shallow tree of the staged directory (top 2 levels)
Write-Host "Archive layout (top 2 levels):" -ForegroundColor Cyan
Get-ChildItem -Path $stageDir -Force | Sort-Object PSIsContainer -Descending | ForEach-Object {
    if ($_.PSIsContainer) {
        Write-Host "  $($_.Name)/"
        Get-ChildItem -Path $_.FullName -Force | Select-Object -First 8 | ForEach-Object {
            $marker = if ($_.PSIsContainer) { "/" } else { "" }
            Write-Host "    $($_.Name)$marker"
        }
        $extra = (Get-ChildItem -Path $_.FullName -Force).Count - 8
        if ($extra -gt 0) { Write-Host "    ... and $extra more" -ForegroundColor DarkGray }
    } else {
        Write-Host "  $($_.Name)"
    }
}

# ---- Step 7: cleanup staging directory -------------------------------------
Write-Host ""
Write-Host "Cleaning up staging directory..."
Remove-Item $buildDir -Recurse -Force

Write-Host ""
Write-Host "Done. Upload reelvana_final.zip to the course submission system." -ForegroundColor Green
Write-Host ""
Write-Host "Recommended verification before submitting:" -ForegroundColor Cyan
Write-Host "  1. Expand-Archive reelvana_final.zip -DestinationPath C:\temp\reelvana_check -Force"
Write-Host "  2. cd C:\temp\reelvana_check\reelvana_final"
Write-Host "  3. python -m venv venv; venv\Scripts\Activate.ps1"
Write-Host "  4. pip install -r requirements.txt"
Write-Host "  5. python app.py  -> open http://localhost:5000"
