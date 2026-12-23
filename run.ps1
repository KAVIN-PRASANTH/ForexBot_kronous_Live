# BinaryBot Multi-Model AI Forecasting & Deriv Demo Trading - Execution Script
[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ForwardArgs
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$VenvActivate = Join-Path $ProjectRoot ".venv\Scripts\Activate.ps1"
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment not found at $VenvPython. Run '.\setup.ps1' first."
}

if (Test-Path $VenvActivate) {
    . $VenvActivate
}

$env:PYTHONPATH = $ProjectRoot
$env:HF_HOME = Join-Path $ProjectRoot "models\hf_cache"
$env:HF_HUB_CACHE = Join-Path $ProjectRoot "models\hf_cache"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

Write-Host "=== BINARYBOT MULTI-MODEL AI ENGINE STARTUP ===" -ForegroundColor Cyan

# Validate configuration before launch
& $VenvPython -c @"
import json
from config.settings import get_settings

s = get_settings()
s.assert_research_only()
print('Config validated:', json.dumps(s.safe_summary()))
"@
if ($LASTEXITCODE -ne 0) { throw "Configuration validation failed." }

if (-not $ForwardArgs -or $ForwardArgs.Count -eq 0) {
    & $VenvPython (Join-Path $ProjectRoot "main.py") live
} else {
    & $VenvPython (Join-Path $ProjectRoot "main.py") @ForwardArgs
}
exit $LASTEXITCODE
