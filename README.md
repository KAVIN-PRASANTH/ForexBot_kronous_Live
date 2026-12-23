# Kronos AI Binary Trading Research System

Local financial market forecasting and zero-leakage directional evaluation system integrating the official **Kronos** K-line foundation model (`https://github.com/shiyu-coder/Kronos`) with the **Deriv v1 Options WebSocket** market data API (`wss://api.derivws.com/trading/v1/options/ws/public`).

> **Research & Paper Evaluation Only**: `TRADING_ENABLED=false` and `REAL_TRADING_ENABLED=false`. Real-money execution, deposits, and withdrawals are strictly prohibited, and raw model forecasts are not presented as verified win probabilities.

---

## Key Features
- **Official Kronos Pretrained Models** stored persistently under `E:\BinaryBot_AIBOT\models\kronos`:
  - `NeoQuasar/Kronos-base` (`NeoQuasar/Kronos-Tokenizer-base`, context up to 512)
  - `NeoQuasar/Kronos-small` (`NeoQuasar/Kronos-Tokenizer-base`, context up to 512)
  - `NeoQuasar/Kronos-mini` (`NeoQuasar/Kronos-Tokenizer-2k`, context up to 2048)
  - Loaded once at startup with automatic CPU / NVIDIA CUDA detection (`MODEL_DEVICE=auto`) and non-blocking single-flight execution.
- **Asynchronous Deriv Market Data Client** (`src/deriv/`):
  - Multiplexed `req_id` request-response handling over persistent WebSocket.
  - Dynamic symbol discovery (`active_symbols`) supporting Forex and Synthetic Indices.
  - Historical completed candle & tick retrieval without fabricating market volume.
  - Heartbeat keepalive (`ping`), exponential backoff reconnection, subscription restoration, post-reconnect gap backfill, and graceful shutdown.
- **Live Tick-to-Candle Aggregation** (`src/market_data/`):
  - Configurable UTC candle intervals (`60s`, `300s`, and experimental `30s` tick-based aggregation).
  - Deduplication, chronological sorting, missing-interval detection, late-tick filtering, and incomplete-bar exclusion from standard closed-candle inference.
- **Decoupled Direction & Walk-Forward Evaluation** (`src/forecasting/`, `src/evaluation/`):
  - Separate `DirectionClassifier` (`UP`, `DOWN`, `NEUTRAL`) comparing predicted close against observed reference close.
  - Persistent CSV/JSONL storage under `data/historical/`, `data/predictions/`, `data/evaluation/`, and `logs/`.
  - Strictly causal walk-forward backtesting with precision, recall, confusion matrix, inference latency, binary payout simulation, and momentum + random baselines.

---

## Project Structure

```text
E:\BinaryBot_AIBOT\
├── Kronos\                 # Official Kronos repo (cloned by setup.ps1)
├── models\                 # Local persistent Hugging Face cache & model weights
├── config\
│   └── settings.py         # Environment & model configuration
├── src\
│   ├── deriv\              # WebSocket client, historical fetcher, live feed
│   ├── market_data\        # Validator, candle builder, rolling buffer
│   ├── forecasting\        # Kronos loader, async predictor, direction classifier
│   ├── evaluation\         # Walk-forward backtest, metrics, persistent tracker
│   └── utils\              # Redacting logger & CSV/JSONL storage
├── data\
│   ├── historical\
│   ├── predictions\
│   └── evaluation\
├── logs\
├── tests\
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
├── main.py
├── setup.ps1
├── run.ps1
└── README.md
```

---

## Quick Start (Windows PowerShell)

### 1. Automated Setup & Run
```powershell
cd E:\BinaryBot_AIBOT
.\setup.ps1
.\run.ps1
```

### 2. Direct Python Commands
```powershell
cd E:\BinaryBot_AIBOT

# Validate configuration, model loading, sample dataset inference, and Deriv connectivity
.\.venv\Scripts\python.exe main.py check

# Discover live Deriv symbols (Forex & Synthetic Indices)
.\.venv\Scripts\python.exe main.py symbols --open-only

# Start live terminal dashboard and forecasting loop (paper evaluation)
.\.venv\Scripts\python.exe main.py live --symbol R_100 --interval 60

# Check Deriv demo account balance and dry-run proposal
.\.venv\Scripts\python.exe main.py demo-check --symbol R_100 --stake 1.0 --duration 60

# Place a single Kronos-driven DEMO trade on Deriv (account_type='demo' strictly enforced)
.\.venv\Scripts\python.exe main.py demo-trade --symbol R_100 --auto --stake 1.0 --duration 60 --wait-settle

# Run live loop with automatic risk-checked DEMO execution on closed candles
.\.venv\Scripts\python.exe main.py live --symbol R_100 --interval 60 --demo-trade --stake 1.0 --duration 60

# Run strict walk-forward evaluation with baselines
.\.venv\Scripts\python.exe main.py backtest --symbol R_100 --interval 60 --total-candles 500 --context 400 --step 10
```

### 3. Run Tests
```powershell
cd E:\BinaryBot_AIBOT
.\.venv\Scripts\pytest.exe tests -v
```

