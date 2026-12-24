# Kalshi Trading Bot

[![CI](https://github.com/karshincheo/kalshi-trading/actions/workflows/ci.yml/badge.svg)](https://github.com/karshincheo/kalshi-trading/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An autonomous prediction market trading system for [Kalshi](https://kalshi.com). It has two parts: a FastAPI trading bot with five strategies and a paper-trading broker, and an LLM-driven research loop that writes temperature-market strategies, checks the generated code for unsafe operations, backtests it in a sandbox, and commits the ones that score better.

This is a research and engineering project. It has not traded real money, and nothing here is a claim of profit.

> **Provenance:** built locally over several weeks and imported in one commit. It is now developed in the open, so the history starts thin. This repo contains the Python backend. The monitoring dashboard lives in a private deployment.

---

## Run it yourself in 60 seconds

No API keys. No network needed once the packages are installed. Python 3.11 or newer.

```bash
git clone https://github.com/karshincheo/kalshi-trading.git
cd kalshi-trading
python -m venv .venv && source .venv/bin/activate
pip install -e backend
make demo
```

The install is the slow part. The demo itself takes about five seconds. This is its real output:

<!-- demo-output:start -->
```
Kalshi autoresearch demo (offline, no API keys)

[1/3] Safety gate: can this generated code be allowed to run?
-------------------------------------------------------------
  REJECT  reads a local file           Blocked call: open() (line 2)
  REJECT  calls out to the network     Blocked import: requests (line 1)
  REJECT  shells out                   Blocked import: subprocess (line 1)
  REJECT  evaluates a dynamic string   Blocked call: eval() (line 2)
  REJECT  has no predict() function    Missing required function: predict(row)
  ACCEPT  seed_strategy.py             no forbidden imports or calls
  ACCEPT  fade_longshot.py             no forbidden imports or calls
  Second layer: an infinite loop passes the static check, so it runs in a
  subprocess with a 2s limit. Result: killed after 2.0s.
  The static check is a pre-filter, not a security boundary. See the README.

[2/3] Data checks: how much evidence is there, and does anything leak?
----------------------------------------------------------------------
  Dataset: data/autoresearch/sample/backtest_sample.parquet
  185 rows: hourly snapshots of 5 markets from 1 event.
  Share of rows that resolved YES: 21.1%
  LEAK: forecast_high_f equals actual_high_f on every row.
  A forecast that matches the outcome exactly is the answer, so the whole
  forecast family is withheld from strategies:
    forecast_high_f, forecast_low_f, forecast_lead_days, forecast_vs_strike,
    forecast_vs_climo

[3/3] Backtest: does anything beat the market's own price?
----------------------------------------------------------
  $10,000 start, 0.25x Kelly sizing, orders cross the spread, 5 bps slippage, 7 bps fee.

  Strategy           Brier  vs market  Signals  Fills  Positions  Won    Net P&L   Return  Max DD
  -----------------------------------------------------------------------------------------------
  market price      0.0828   baseline        -      -          -    -          -        -       -
  seed_strategy     0.0828    +0.0000        0      0          0    0      +0.00   +0.00%   0.00%
  fade_longshot     0.0826    -0.0002        3      1          1    1     +51.37   +0.51%   0.85%

  Brier: lower is better. 'vs market' below zero means better calibrated than the price.
  Signals: rows where the strategy asked to trade. Fills: orders that executed.
  A signal does not fill when the edge is under 2 cents after crossing the
  spread, when there is no quote, or when it would flip an open position.
  Positions: markets entered and held to settlement. P&L is net of fees.

How to read this
----------------
  seed_strategy: no trades. It needs forecast_high_f, which was
  withheld or is missing, so it passes on every row and echoes the price.
  fade_longshot: beat the market's Brier score by 0.0002
  and made $51.37 on 1 position (1 won, 3 signals, 1 fill).
  Do not read any of this as an edge. Sample size: 1 event. Markets in
  the same event settle on the same temperature reading, and the 185 rows
  are repeated looks at them. That is far too little independent evidence
  to show an edge in either direction, so no confidence interval or Sharpe
  ratio is reported.
  Nothing was fitted to this sample. The baseline's two parameters were fixed
  before its first run.
  What this demo shows is the harness: unsafe code is stopped, leaked
  features are caught, and results are scored against the market.
```
<!-- demo-output:end -->

A unit test compares this block with what the code prints, and CI runs `make demo` on every push, so the block cannot go stale.

### What you are looking at

**1. Safety gate.** The research loop runs code that a language model wrote. Before any of it runs, a static check walks the syntax tree and rejects forbidden imports and calls. The five rejected snippets are the kind of thing a model could plausibly produce. Code that passes still runs in a separate subprocess with a time limit, which is what stops the infinite loop. The static check is a pre-filter and not a security boundary. See [Containment](#containment) below.

**2. Data checks.** The harness counts independent events, not rows, and it looks for features that give away the answer. It found one in its own bundled sample: `forecast_high_f` is identical to the realized high on every row. A strategy that read it would look brilliant and be worthless. So the harness withholds the forecast columns before any strategy sees the data. The cause is a real bug in the data pipeline. It is listed under [Known limitations](#known-limitations).

**3. Backtest.** Each strategy is scored against the market's own price, using the [Brier score](https://en.wikipedia.org/wiki/Brier_score) (lower is better).

- `market price` is the reference. If you just believed the market, this is your score.
- `seed_strategy` is the starting point the research loop evolves from. It needs the weather forecast. With the forecast withheld it passes on every row and echoes the market price, which is why its score equals the market's and it makes no trades.
- `fade_longshot` is a simple baseline that uses prices only. It bets that contracts at 10 cents or less are overpriced and contracts at 90 cents or more are underpriced. It asked to trade three times. One order filled. One had less than 2 cents of edge left after crossing the bid-ask spread. The last was a YES order against an ask of $1.00, so there was nothing to buy.

### An honest reading of the result

The baseline made $51.37 on one bet and its Brier score was 0.0002 better than the market's. That is not evidence of an edge.

- The sample is one event: the Boston high temperature on one day in March 2026. All five markets settle on the same thermometer reading. The 185 rows are hourly looks at those five markets, not 185 independent trials.
- The one filled bet was a NO on a contract priced near 5 cents. Bets like that win most of the time and lose about twenty times the gain when they lose. One win says nothing.
- A Brier difference of 0.0002 on one event is noise.
- Nothing was fitted. The baseline has two parameters (10 cents and one half). They are round numbers that were fixed before its first run on this sample.

What the demo does show is the evaluation harness: unsafe code is stopped, leaked features are caught, orders pay the spread and fees, and every result is compared with the market instead of with zero. A real claim would need hundreds of independent events and a holdout period. The research loop is built to split data by date for that reason, and this repo does not yet ship enough collected data to make such a claim.

---

## Architecture

```
backend/                        # FastAPI trading bot + autoresearch engine
└── app/
    ├── autoresearch/           # Autonomous Climate Quant Researcher
    ├── broker/                 # Kalshi API client + PaperBroker simulator
    ├── core/
    │   ├── strategies/         # 5 trading strategies
    │   ├── math/               # Kelly, DEPO, HRP, Brier metrics
    │   └── risk/               # Circuit breakers
    ├── services/               # Trading engine, backtester, portfolio
    └── api/                    # REST + WebSocket endpoints
```

---

## Trading Strategies

Each row is a hypothesis that the code implements. None of them is a measured result.

| Strategy | Hypothesis |
|----------|------------|
| **Longshot Bias** | Markets overprice extreme probabilities (YES at 97 cents and above). Fade them back toward the mean. |
| **Avellaneda-Stoikov Market Making** | Quote both sides and earn the bid-ask spread, with a jump-diffusion adjustment near resolution. |
| **Nowcasting** | Use BLS and FRED data to estimate CPI, jobs and Fed rate outcomes before the official release. |
| **Cross-Market Arbitrage** | Trade price gaps between Kalshi and Polymarket on the same event. |
| **LIP Optimizer** | Optimize for Kalshi's Liquidity Incentive Program rewards. |

All strategies extend `AbstractStrategy` and produce `Signal` objects. The trading engine sizes them with the Kelly criterion and DEPO portfolio optimization, behind circuit breakers.

---

## Autonomous Climate Quant Researcher

The `app/autoresearch/` module is an LLM-driven research loop. It writes, backtests and evolves trading strategies for Kalshi's daily temperature markets.

```
┌──────────────────────────────────────────────────────────┐
│                     RESEARCH LOOP                         │
│                                                          │
│  Collect Kalshi data → Build dataset (Kalshi + weather)  │
│       ↓                                                  │
│  Evaluate current strategy → Prompt Claude               │
│       ↓                                                  │
│  Extract code → Validate (AST) → Sandbox execution       │
│       ↓                                                  │
│  Score (Brier + Sharpe) → Accept/reject → Git commit     │
│       ↓                                                  │
│  Repeat for N iterations                                 │
└──────────────────────────────────────────────────────────┘
```

**Optimization target:** Brier score on a validation split. Secondary: Sharpe ratio above 1.5.

**Anti-overfitting:** the data is split into train, validation and holdout by `target_date`. The loop never evaluates on holdout. Final evaluation is manual and one-shot.

**Leak check:** `app/autoresearch/dataset.py` flags any feature that equals a label on every row. `evaluate` and `demo` withhold such features. The research loop logs a warning when it finds one.

**Backtest simulator:** market orders cross the spread (YES pays the ask, NO pays one minus the bid), plus slippage and fees. Sizing is fractional Kelly at the fill price, capped at 10% of cash per order. Repeat buys add to a position. Profit and loss is net of fees.

<a id="containment"></a>
**Containment (defense in depth, not a security boundary):** generated code passes an AST pre-filter (import whitelist, blocked builtins) and runs in an isolated subprocess with a 60-second timeout. The AST pass alone can be bypassed by dynamic-attribute escapes. [The test suite pins this explicitly](backend/app/tests/unit/test_sandbox_validator.py). The subprocess layer is what bounds buggy generated code. Truly hostile code would need a real jail.

---

## Known limitations

These are open problems. They are written down so that nobody has to find them the hard way.

1. **The forecast feature is not a forecast.** `weather_client.get_forecast_for_date` reads the same Open-Meteo archive endpoint as the observations, so it returns what actually happened and `forecast_high_f` equals the realized high. Any strategy the research loop evolves on this data can read the outcome. The leak check catches it and the loop now warns, but the real fix is to use a source of forecasts as they were issued. Until then, scores from the research loop are not valid research results.
2. **Outcome labels assume threshold markets.** `prepare.py` labels a market YES when the temperature is at or above the strike. Kalshi's current temperature markets are mostly range buckets ("38 to 39 degrees"), where that rule is wrong. The bundled sample was built separately and its labels are consistent with bucket settlement: exactly one of the five buckets resolves YES.
3. **The seed strategy has the same blind spot.** It models "high at or above strike" and does not know about buckets.
4. **The bundled sample is one event.** It is enough to exercise the harness and nothing more.
5. **Sharpe is rough.** The evaluator annualizes per-snapshot equity changes as if each snapshot were a trading day. The demo does not print it.
6. **Fills are simulated.** There is no order book depth or market impact in the backtest.

---

## AI tooling & techniques

- **Model:** Claude (Sonnet) via the Anthropic API writes the candidate strategy code on every research iteration.
- **Closed-loop code generation with guardrails:** prompt, extract code, AST validation, sandboxed backtest, accept or reject on score, git commit. Every accepted strategy lands as a commit, so the model's progress has an audit trail.
- **Evals as the optimization target:** the loop optimizes a measured Brier score with a Sharpe gate, not a subjective judgment of the generated code.

---

## Quickstart

### Prerequisites
- Python 3.11+

### Backend

```bash
cd backend

# Install dependencies
pip install -e .

# Configure environment
cp .env.example .env
# Edit .env and set BROKER_MODE=paper to start (no API keys needed)

# Run database migrations
python -m alembic upgrade head

# Start the server
python start_server.py
# or: uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Backend runs at `http://localhost:8000`. API docs at `http://localhost:8000/docs`.

### Tests and lint

```bash
pip install -e backend pytest ruff
ruff check backend                                  # from the repo root
cd backend && pytest app/tests -q --strict-markers  # 100+ unit tests, no keys needed
```

### Troubleshooting

- `unable to open database file`: the SQLite data directory is created on first
  run. If you see this from alembic, run `mkdir -p data` inside `backend/` first.
- `BackendUnavailable` from pip: upgrade pip and setuptools (`pip install -U pip setuptools`).
- No API keys are needed in `BROKER_MODE=paper`. Live mode requires Kalshi credentials in `.env`.

---

## Autoresearch CLI

```bash
cd backend

# Offline demo: safety gate, data checks, backtest table (same as `make demo`)
python -m app.autoresearch demo

# Score one strategy file on the bundled sample
python -m app.autoresearch evaluate app/autoresearch/strategies/fade_longshot.py \
    --dataset data/autoresearch/sample/backtest_sample.parquet
```

The full loop needs network access and an Anthropic API key:

```bash
cd backend

# Step 1: Start collecting Kalshi temperature market data
python -m app.autoresearch collect
# Runs every 5 minutes, stores Parquet snapshots to data/autoresearch/kalshi_cache/

# Step 2: Run the optimization loop
export AUTORESEARCH_ANTHROPIC_API_KEY=sk-ant-...
python -m app.autoresearch run --iterations 100 --model claude-sonnet-4-20250514

# Step 3: Evaluate best strategy on holdout set
python -m app.autoresearch evaluate data/autoresearch/iterations/best_strategy.py
```

**Model options** (the costs are rough estimates, not measurements):
- `claude-sonnet-4-20250514`: fast, about $0.01 to $0.03 per iteration. The default.
- `claude-opus-4-20250514`: higher quality, about $0.15 to $0.30 per iteration.

---

## Configuration

All settings are loaded from environment variables (prefix `AUTORESEARCH_` for the research module):

| Variable | Default | Description |
|----------|---------|-------------|
| `BROKER_MODE` | `paper` | `paper` / `demo` / `live` |
| `PAPER_INITIAL_BALANCE` | `10000` | Starting virtual balance |
| `AUTORESEARCH_ANTHROPIC_API_KEY` | (none) | Anthropic API key for the research loop |
| `AUTORESEARCH_ANTHROPIC_MODEL` | `claude-sonnet-4-20250514` | LLM model |
| `AUTORESEARCH_MAX_ITERATIONS` | `1000` | Research loop iterations |
| `AUTORESEARCH_TARGET_BRIER` | `0.15` | Stop when Brier score reaches this |
| `AUTORESEARCH_SANDBOX_TIMEOUT_SECONDS` | `60` | Max strategy execution time |
| `AUTORESEARCH_MAX_DAILY_SPEND` | `50.0` | Live trading daily cap (Phase 3) |

---

## Rollout Phases

| Phase | Description | Status |
|-------|-------------|--------|
| **Phase 1: Dry Run** | Run the research loop on collected data. Fix the forecast leak first (see Known limitations). | In progress |
| **Phase 2: Paper Trading** | Best strategy runs on live feed, logs intended trades, no capital. | Planned |
| **Phase 3: Live ($50/day)** | Connect Kalshi API, cap daily exposure to $50 to monitor real-world slippage. | Planned |

---

## Key Files

| File | Purpose |
|------|---------|
| `backend/app/autoresearch/loop.py` | Orchestrator. Drives the LLM research loop |
| `backend/app/autoresearch/evaluate.py` | Backtesting engine. Runs strategies via the sandbox and simulates fills |
| `backend/app/autoresearch/sandbox.py` | AST validation + subprocess isolation |
| `backend/app/autoresearch/dataset.py` | Prebuilt dataset loader and look-ahead leak check |
| `backend/app/autoresearch/demo.py` | The offline demo behind `make demo` |
| `backend/app/autoresearch/prepare.py` | Data pipeline. Merges Kalshi + Open-Meteo weather data |
| `backend/app/autoresearch/program.md` | LLM system prompt and strategy interface contract |
| `backend/app/autoresearch/strategies/` | Seed strategy and the `fade_longshot` baseline |
| `backend/app/core/strategies/` | Five trading strategies |
| `backend/app/services/trading_engine.py` | Signal → Kelly sizing → circuit breaker → order |
| `backend/app/services/backtest_engine.py` | Walk-forward backtester |
| `backend/app/broker/paper_broker.py` | Paper trading simulator with slippage + fee modeling |
