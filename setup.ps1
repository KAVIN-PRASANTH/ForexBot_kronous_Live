# BinaryBot Multi-Model AI Forecasting & Deriv Demo Trading System - Windows Setup Script
[CmdletBinding()]
param(
    [switch]$SkipModelDownload,
    [switch]$SkipVerification
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

Write-Host "=== BINARYBOT MULTI-MODEL AI RESEARCH SYSTEM SETUP ===" -ForegroundColor Cyan
Write-Host "Project Root: $ProjectRoot"

# 1. Select Python 3.12 (preferred) or Python 3.11+
$PythonLauncher = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    $py312 = & py -3.12 -c "import sys; print(sys.executable)" 2>$null
    if ($LASTEXITCODE -eq 0 -and $py312) {
        $PythonLauncher = @("py", "-3.12")
    }
}
if (-not $PythonLauncher) {
    if (Get-Command python -ErrorAction SilentlyContinue) {
        $PythonLauncher = @("python")
    } else {
        throw "Python 3.11+ (recommended 3.12) was not found on PATH."
    }
}

# 2. Create or reuse isolated virtual environment
$VenvDir = Join-Path $ProjectRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$VenvPip = Join-Path $VenvDir "Scripts\pip.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "[1/6] Creating virtual environment at $VenvDir..." -ForegroundColor Yellow
    if ($PythonLauncher.Length -eq 2) {
        & $PythonLauncher[0] $PythonLauncher[1] -m venv $VenvDir
    } else {
        & $PythonLauncher[0] -m venv $VenvDir
    }
    if ($LASTEXITCODE -ne 0) { throw "Failed to create virtual environment." }
} else {
    Write-Host "[1/6] Reusing existing virtual environment at $VenvDir" -ForegroundColor Green
}
& $VenvPython --version

# 3. Detect NVIDIA GPU / CUDA
$HasNvidia = $false
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    & nvidia-smi 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) {
        $HasNvidia = $true
        Write-Host "[GPU] NVIDIA GPU detected via nvidia-smi." -ForegroundColor Green
    }
}
if (-not $HasNvidia) {
    Write-Host "[GPU] No NVIDIA CUDA GPU detected; configuring CPU execution support." -ForegroundColor Yellow
}

# 4. Clone official Kronos & Chronos repositories into repositories/
$ReposDir = Join-Path $ProjectRoot "repositories"
New-Item -ItemType Directory -Force -Path $ReposDir | Out-Null

$KronosDir = Join-Path $ReposDir "Kronos"
if (-not (Test-Path (Join-Path $KronosDir "model\kronos.py"))) {
    Write-Host "[2/6] Cloning official Kronos repository..." -ForegroundColor Yellow
    git clone https://github.com/shiyu-coder/Kronos $KronosDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to clone Kronos repository." }
} else {
    Write-Host "[2/6] Official Kronos repository present at $KronosDir" -ForegroundColor Green
}

$ChronosDir = Join-Path $ReposDir "Chronos"
if (-not (Test-Path (Join-Path $ChronosDir "src\chronos\__init__.py"))) {
    Write-Host "[2/6] Cloning official Amazon Chronos repository..." -ForegroundColor Yellow
    git clone https://github.com/amazon-science/chronos-forecasting $ChronosDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to clone Chronos repository." }
} else {
    Write-Host "[2/6] Official Amazon Chronos repository present at $ChronosDir" -ForegroundColor Green
}

$XgbDir = Join-Path $ReposDir "XGBoost"
if (-not (Test-Path (Join-Path $XgbDir "python-package\pyproject.toml"))) {
    Write-Host "[2/6] Cloning official XGBoost repository..." -ForegroundColor Yellow
    git clone --depth 1 https://github.com/dmlc/xgboost $XgbDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to clone XGBoost repository." }
} else {
    Write-Host "[2/6] Official XGBoost repository present at $XgbDir" -ForegroundColor Green
}

$LgbDir = Join-Path $ReposDir "LightGBM"
if (-not (Test-Path (Join-Path $LgbDir "python-package\pyproject.toml"))) {
    Write-Host "[2/6] Cloning official LightGBM repository..." -ForegroundColor Yellow
    git clone --depth 1 https://github.com/microsoft/LightGBM $LgbDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to clone LightGBM repository." }
} else {
    Write-Host "[2/6] Official LightGBM repository present at $LgbDir" -ForegroundColor Green
}

$CbDir = Join-Path $ReposDir "CatBoost"
if (-not (Test-Path (Join-Path $CbDir "catboost\python-package\setup.py"))) {
    Write-Host "[2/6] Cloning official CatBoost repository..." -ForegroundColor Yellow
    git clone --depth 1 https://github.com/catboost/catboost $CbDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to clone CatBoost repository." }
} else {
    Write-Host "[2/6] Official CatBoost repository present at $CbDir" -ForegroundColor Green
}

# 5. Install Python dependencies + Chronos editable package
Write-Host "[3/6] Installing compatible dependencies..." -ForegroundColor Yellow
& $VenvPython -m pip install --upgrade pip
if (-not $HasNvidia) {
    & $VenvPip install "torch>=2.7,<3" --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw "Failed installing CPU PyTorch." }
}
& $VenvPip install -r (Join-Path $ProjectRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "Failed installing requirements.txt." }
& $VenvPip install --no-build-isolation -e $ChronosDir
if ($LASTEXITCODE -ne 0) { throw "Failed installing chronos-forecasting package." }
& $VenvPip check
if ($LASTEXITCODE -ne 0) { throw "pip dependency check reported conflicts." }

# 6. Prepare environment file & migrate legacy Kronos data
$EnvFile = Join-Path $ProjectRoot ".env"
$EnvExample = Join-Path $ProjectRoot ".env.example"
if (-not (Test-Path $EnvFile) -and (Test-Path $EnvExample)) {
    Copy-Item $EnvExample $EnvFile
    Write-Host "[ENV] Created .env from .env.example." -ForegroundColor Yellow
}

$env:PYTHONPATH = $ProjectRoot
$env:HF_HOME = Join-Path $ProjectRoot "models\hf_cache"
$env:HF_HUB_CACHE = Join-Path $ProjectRoot "models\hf_cache"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

Write-Host "[4/6] Migrating legacy Kronos ledgers (if any)..." -ForegroundColor Yellow
& $VenvPython -m main migrate-data 2>$null | Out-Null

# 7. Download Kronos and Chronos model weights locally into models/
if (-not $SkipModelDownload) {
    Write-Host "[5/6] Preparing Kronos & Chronos models in $(Join-Path $ProjectRoot 'models')..." -ForegroundColor Yellow
    & $VenvPython -c @"
from config.settings import get_settings
from src.forecasting.kronos.loader import resolve_or_download_model_dir
from src.forecasting.chronos.loader import resolve_or_download_chronos_dir

settings = get_settings()
for repo in [
    settings.kronos_tokenizer,
    settings.kronos_model,
    'NeoQuasar/Kronos-Tokenizer-base',
    'NeoQuasar/Kronos-base',
    'NeoQuasar/Kronos-small',
    'NeoQuasar/Kronos-Tokenizer-2k',
    'NeoQuasar/Kronos-mini',
]:
    p = resolve_or_download_model_dir(repo, settings)
    print(f'[KRONOS READY] {repo} -> {p}')

cp = resolve_or_download_chronos_dir(settings.chronos_model, settings)
print(f'[CHRONOS READY] {settings.chronos_model} -> {cp}')
"@
    if ($LASTEXITCODE -ne 0) { throw "Model preparation failed." }

    Write-Host "[5/6] Ensuring XGBoost, LightGBM, and CatBoost initial models are trained..." -ForegroundColor Yellow
    & $VenvPython -m main train
    if ($LASTEXITCODE -ne 0) { throw "Tabular model training failed." }
} else {
    Write-Host "[5/6] Skipping model download (-SkipModelDownload)" -ForegroundColor Yellow
}

# 8. Validate configuration and model loading
if (-not $SkipVerification) {
    Write-Host "[6/6] Validating configuration and multi-model loading..." -ForegroundColor Yellow
    & $VenvPython -c @"
import json
from config.settings import get_settings
from src.forecasting.manager import ForecastManager

settings = get_settings()
settings.assert_research_only()
mgr = ForecastManager(settings=settings)
health = mgr.load_all()
print(json.dumps({'config': settings.safe_summary(), 'models': health}, indent=2, default=str))
mgr.close()
"@
    if ($LASTEXITCODE -ne 0) { throw "Configuration/model verification failed." }
}

Write-Host "Setup complete. Run '.\run.ps1' to launch the multi-model live dashboard." -ForegroundColor Green
