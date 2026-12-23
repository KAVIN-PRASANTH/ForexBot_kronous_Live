# BinaryBot — Multi-Model AI Forecasting & Deriv Demo Trading Engine

Multi-model live market forecasting, zero-leakage evaluation, and **verified demo-only** Deriv contract execution system built in `E:\BinaryBot_AIBOT`.

It runs **three independently monitored engines** sharing one Deriv market data connection and verified demo account:
1. **Engine 1 — Kronos** (`repositories/Kronos`, `NeoQuasar/Kronos-base`)
2. **Engine 2 — Amazon Chronos** (`repositories/Chronos`, `amazon/chronos-3-mini`)
3. **Engine 3 — Combined Decision Engine** (`strict_agreement` on matched market opportunities)

> **Safety Policy**: `REAL_TRADING_ENABLED=false` and `TRADING_ENABLED=false`. Real-money execution, deposits, and withdrawals are strictly prohibited. All demo purchases require positive verification of `account_type == "demo"` from Deriv.

---

## Architecture

```text
E:\BinaryBot_AIBOT\
├── repositories\
│   ├── Kronos\             # Official Kronos repo
│   └── Chronos\            # Official Amazon Chronos repo
├── models\
│   ├── kronos\             # Locally cached Kronos weights
│   └── chronos\            # Locally cached Chronos weights
├── config\
│   ├── settings.py         # Unified dynamic configuration
│   ├── model_config.py     # Model descriptors (Kronos, Chronos, extensible)
│   └── execution_config.py # Per-engine & global exposure policies
├── src\
│   ├── deriv\              # Shared WS, auth, historical, live feed, proposals, execution, settlement
│   ├── market_data\        # Validator, tick-to-candle builder, rolling buffer, snapshot dispatcher
│   ├── forecasting\        # BasePredictor, schemas, registry, manager, kronos/, chronos/
│   ├── engines\            # KronosEngine, ChronosEngine, CombinedEngine
│   ├── ensemble\           # Agreement validation, voting, combined decisions
│   ├── execution\          # Safety gate, independent ledgers, serialized order router, manager
│   ├── evaluation\         # Prediction evaluator, trade evaluator, comparison, walk-forward backtest
│   ├── dashboard\          # Rich 3-panel terminal dashboard + comparison summary
│   ├── storage\            # Crash-safe JSONL/CSV stores & legacy migration
│   └── utils\              # Redacting logger & compatibility helpers
├── data\
│   ├── historical\
│   ├── live\
│   ├── predictions\{kronos,chronos,combined}\
│   ├── trades\{kronos,chronos,combined}\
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
# All 3 engines (Kronos, Chronos, Combined) with demo trading
.\run.ps1 live --symbol R_100 --interval 60 --mode all

# Individual or Combined-only execution modes
.\run.ps1 live --symbol R_100 --interval 60 --mode kronos
.\run.ps1 live --symbol R_100 --interval 60 --mode chronos
.\run.ps1 live --symbol R_100 --interval 60 --mode combined

# Forecasting & accuracy evaluation only (no demo contract purchases)
.\run.ps1 live --symbol R_100 --interval 60 --forecast-only

# System & model health check (Kronos + Chronos + Deriv demo check)
.\run.ps1 check

# Multi-model walk-forward historical backtest
.\run.ps1 backtest --symbol R_100 --interval 60 --total-candles 500 --context 400 --step 10

# Reset all saved predictions, trades, evaluations, and cached candle CSVs for a fresh start
.\run.ps1 reset-data

# Run full test suite
.\.venv\Scripts\pytest.exe tests -v
```

### Default Live Execution Policy
- **Predictions**: Generated only when each closed candle finishes (waiting for the active forming candle on startup rather than predicting mid-candle).
- **Demo Trades**: `KRONOS_DEMO_EXECUTION_ENABLED=false` and `CHRONOS_DEMO_EXECUTION_ENABLED=false` keep both individual models in prediction/accuracy evaluation mode, while `COMBINED_DEMO_EXECUTION_ENABLED=true` routes actual Deriv demo contracts **only** for the **Combined** agreement engine.
