# BinaryBot — 5-Model AI Forecasting & Deriv Demo Trading Engine

Multi-model live market forecasting, chronological zero-leakage evaluation, and **verified demo-only** Deriv contract execution system built in `E:\BinaryBot_AIBOT`.

It runs **six independently monitored engines** sharing one Deriv market data connection and verified demo account:
1. **Engine 1 — Kronos** (`repositories/Kronos`, `NeoQuasar/Kronos-base`)
2. **Engine 2 — Amazon Chronos** (`repositories/Chronos`, `amazon/chronos-3-mini`)
3. **Engine 3 — XGBoost** (`repositories/XGBoost`, `models/xgboost`)
4. **Engine 4 — LightGBM** (`repositories/LightGBM`, `models/lightgbm`)
5. **Engine 5 — CatBoost** (`repositories/CatBoost`, `models/catboost`)
6. **Engine 6 — Combined Decision Engine** (`strict_agreement` across active models, configurable with `majority_vote` / `weighted_voting`)

> **Safety Policy**: `REAL_TRADING_ENABLED=false` and `TRADING_ENABLED=false`. Real-money execution, deposits, and withdrawals are strictly prohibited. All demo purchases require positive verification of `account_type == "demo"` from Deriv.

---

## Architecture

```text
E:\BinaryBot_AIBOT\
├── repositories\
│   ├── Kronos\             # Official Kronos repo
│   ├── Chronos\            # Official Amazon Chronos repo
│   ├── XGBoost\            # Official DMLC XGBoost repo
│   ├── LightGBM\           # Official Microsoft LightGBM repo
│   └── CatBoost\           # Official Yandex CatBoost repo
├── models\
│   ├── kronos\             # Locally cached Kronos weights
│   ├── chronos\            # Locally cached Chronos weights
│   ├── xgboost\            # Persisted XGBoost (.ubj + metadata)
│   ├── lightgbm\           # Persisted LightGBM (.txt + metadata)
│   └── catboost\           # Persisted CatBoost (.cbm + metadata)
├── config\
│   ├── settings.py         # Unified dynamic configuration
│   ├── model_config.py     # Model descriptors & hyperparameters
│   └── execution_config.py # Per-engine & global exposure policies
├── src\
│   ├── deriv\              # Shared WS, auth, historical, live feed, proposals, execution, settlement
│   ├── market_data\        # Validator, tick-to-candle builder, rolling buffer, snapshot dispatcher
│   ├── forecasting\        # BasePredictor, schemas, registry, manager, kronos/, chronos/, tabular/, xgboost/, lightgbm/, catboost/
│   ├── engines\            # KronosEngine, ChronosEngine, XGBoostEngine, LightGBMEngine, CatBoostEngine, CombinedEngine
│   ├── ensemble\           # N-model agreement validation, voting strategies, combined decisions
│   ├── execution\          # Safety gate, independent ledgers, serialized order router, manager
│   ├── evaluation\         # Prediction evaluator, trade evaluator, comparison, walk-forward backtest
│   ├── dashboard\          # Rich 6-panel terminal dashboard (5 model + 1 combined) + comparison summary
│   ├── storage\            # Crash-safe JSONL/CSV stores & legacy migration
│   └── utils\              # Redacting logger & compatibility helpers
├── data\
│   ├── historical\
│   ├── live\
│   ├── predictions\{kronos,chronos,xgboost,lightgbm,catboost,combined}\
│   ├── trades\{kronos,chronos,xgboost,lightgbm,catboost,combined}\
│   └── evaluation\
└── tests\
```

---

## Quick Start (Windows PowerShell)

### 1. Setup Environment & Models
```powershell
cd E:\BinaryBot_AIBOT
.\setup.ps1
```

### 2. Start the Live 3-Engine Dashboard & Demo Trading
```powershell
cd E:\BinaryBot_AIBOT
.\run.ps1
```

### 3. Execution Modes & Useful Commands
```powershell
# Train XGBoost, LightGBM, and CatBoost on historical Deriv data
.\run.ps1 train --symbol R_100 --interval 60 --candles 2000

# All 5 models + Combined engine live dashboard & verified demo routing
.\run.ps1 live --symbol R_100 --interval 60 --mode all

# Individual or Combined-only execution modes
.\run.ps1 live --symbol R_100 --interval 60 --mode kronos
.\run.ps1 live --symbol R_100 --interval 60 --mode chronos
.\run.ps1 live --symbol R_100 --interval 60 --mode xgboost
.\run.ps1 live --symbol R_100 --interval 60 --mode lightgbm
.\run.ps1 live --symbol R_100 --interval 60 --mode catboost
.\run.ps1 live --symbol R_100 --interval 60 --mode combined

# Forecasting & accuracy evaluation only (no demo contract purchases)
.\run.ps1 live --symbol R_100 --interval 60 --forecast-only

# System & 5-model health check (Kronos, Chronos, XGBoost, LightGBM, CatBoost + Deriv demo)
.\run.ps1 check

# Multi-model walk-forward historical backtest across all 5 models + Combined
.\run.ps1 backtest --symbol R_100 --interval 60 --total-candles 500 --context 400 --step 10 --mode all

# Reset all saved predictions, trades, evaluations, and cached candle CSVs for a fresh start
.\run.ps1 reset-data

# Run full test suite
.\.venv\Scripts\pytest.exe tests -v
```

### Default Live Execution Policy
- **Predictions**: Generated only when each closed candle finishes (waiting for the active forming candle on startup rather than predicting mid-candle).
- **Demo Trades**: `KRONOS_DEMO_EXECUTION_ENABLED=false`, `CHRONOS_DEMO_EXECUTION_ENABLED=false`, `XGBOOST_DEMO_EXECUTION_ENABLED=false`, `LIGHTGBM_DEMO_EXECUTION_ENABLED=false`, and `CATBOOST_DEMO_EXECUTION_ENABLED=false` keep all 5 individual models in signal/accuracy evaluation mode (`Sig W/L` + `Pred.Acc`), while `COMBINED_DEMO_EXECUTION_ENABLED=true` routes actual Deriv demo contracts when **Combined** triggers. Any engine can be enabled independently for demo trading in `.env`.
