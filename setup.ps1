# Kronos AI Binary Trading Research System - Windows Setup Script
[CmdletBinding()]
param(
    [switch]$SkipModelDownload,
    [switch]$SkipVerification
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

Write-Host "=== KRONOS AI BINARY TRADING RESEARCH SYSTEM SETUP ===" -ForegroundColor Cyan
Write-Host "Project Root: $ProjectRoot"

# 1. Select Python 3.12 (preferred) or default python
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
        throw "Python 3.10+ (recommended 3.12) was not found on PATH."
    }
}

# 2. Create or reuse isolated virtual environment
$VenvDir = Join-Path $ProjectRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$VenvPip = Join-Path $VenvDir "Scripts\pip.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "[1/5] Creating virtual environment at $VenvDir..." -ForegroundColor Yellow
    if ($PythonLauncher.Length -eq 2) {
        & $PythonLauncher[0] $PythonLauncher[1] -m venv $VenvDir
    } else {
        & $PythonLauncher[0] -m venv $VenvDir
    }
    if ($LASTEXITCODE -ne 0) { throw "Failed to create virtual environment." }
} else {
    Write-Host "[1/5] Reusing existing virtual environment at $VenvDir" -ForegroundColor Green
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

# 4. Clone official Kronos repo if missing & install dependencies
$KronosDir = Join-Path $ProjectRoot "Kronos"
if (-not (Test-Path (Join-Path $KronosDir "model\kronos.py"))) {
    Write-Host "[2/5] Cloning official Kronos repository..." -ForegroundColor Yellow
    git clone https://github.com/shiyu-coder/Kronos $KronosDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to clone Kronos repository." }
} else {
    Write-Host "[2/5] Official Kronos repository present at $KronosDir" -ForegroundColor Green
}

Write-Host "[3/5] Installing Python dependencies..." -ForegroundColor Yellow
& $VenvPython -m pip install --upgrade pip
if (-not $HasNvidia) {
    & $VenvPip install torch --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw "Failed installing CPU PyTorch." }
}
& $VenvPip install -r (Join-Path $ProjectRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "Failed installing requirements.txt." }
& $VenvPip check
if ($LASTEXITCODE -ne 0) { throw "pip dependency check reported conflicts." }

# 5. Prepare environment file & persistent directories
$EnvFile = Join-Path $ProjectRoot ".env"
$EnvExample = Join-Path $ProjectRoot ".env.example"
if (-not (Test-Path $EnvFile) -and (Test-Path $EnvExample)) {
    Copy-Item $EnvExample $EnvFile
    Write-Host "[ENV] Created .env from .env.example (fill credentials if needed)." -ForegroundColor Yellow
}

$env:HF_HOME = Join-Path $ProjectRoot "models\hf_cache"
$env:HF_HUB_CACHE = Join-Path $ProjectRoot "models\hf_cache"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

# 6. Download pretrained Kronos models locally into models/
if (-not $SkipModelDownload) {
    Write-Host "[4/5] Preparing Kronos models in $(Join-Path $ProjectRoot 'models')..." -ForegroundColor Yellow
    & $VenvPython -c @"
from config.settings import get_settings
from src.forecasting.kronos_loader import resolve_or_download_model_dir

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
    path = resolve_or_download_model_dir(repo, settings)
    print(f'[MODEL READY] {repo} -> {path}')
"@
    if ($LASTEXITCODE -ne 0) { throw "Model preparation failed." }
} else {
    Write-Host "[4/5] Skipping model download (-SkipModelDownload)" -ForegroundColor Yellow
}

# 7. Validate configuration, model loading, and imports
if (-not $SkipVerification) {
    Write-Host "[5/5] Validating configuration and Kronos loader..." -ForegroundColor Yellow
    & $VenvPython -c @"
import json
from config.settings import get_settings
from src.forecasting.kronos_loader import load_kronos_once

settings = get_settings()
settings.assert_research_only()
loaded = load_kronos_once(settings)
print(json.dumps({
    'config': settings.safe_summary(),
    'loaded_model': loaded.model_repo,
    'device': loaded.device,
    'cuda_available': loaded.cuda_available,
    'load_time_seconds': loaded.load_time_seconds,
}, indent=2))
"@
    if ($LASTEXITCODE -ne 0) { throw "Configuration/model verification failed." }
}

Write-Host "Setup complete. Run '.\run.ps1' to launch the live forecasting dashboard." -ForegroundColor Green

