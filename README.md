# Kalshi Trading Bot

[![CI](https://github.com/karshincheo/kalshi-trading/actions/workflows/ci.yml/badge.svg)](https://github.com/karshincheo/kalshi-trading/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A prediction market research project for [Kalshi](https://kalshi.com). It has two parts:

1. **A research harness** (`backend/app/autoresearch/`). An LLM-driven loop is meant to write temperature-market strategies. The harness runs a static check on the generated code, backtests it in a subprocess with a time limit, scores it against the market's own price, and keeps only candidates that beat it. This part has tests and an offline demo.
2. **A FastAPI trading bot** with a paper-trading broker and five strategy modules. This part is mostly untested, and there is no record in this repo of it running against the live API. See [What is tested](#what-is-tested).

What has and has not happened:

- It has not traded real money. Nothing here is a claim of profit.
- **The research loop has not been run end to end in this repo's history.** No run log and no generated strategy is committed. Its accept and reject logic is tested with a stub in place of the language model. The data collector has been run against the live API. The loop itself has not been run with a real model on real collected data.

> **Provenance:** built locally over several weeks and imported in one commit. It is now developed in the open, so the history starts thin. This repo contains the Python backend. The monitoring dashboard lives in a private deployment.

---

## Run it yourself in 60 seconds

No API keys. No network needed once the packages are installed. Python 3.11 or newer.

```bash
git clone https://github.com/karshincheo/kalshi-trading.git
cd kalshi-trading
python3 -m venv .venv && source .venv/bin/activate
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
  REJECT  reads the labels via pandas  Blocked attribute: .read_parquet (file or network I/O) (line 4)
  REJECT  writes a file via numpy      Blocked attribute: .savetxt (file or network I/O) (line 4)
  REJECT  has no predict() function    Missing required function: predict(row)
  ACCEPT  seed_strategy.py             no blocked imports, names or calls
  ACCEPT  fade_longshot.py             no blocked imports, names or calls
  Second layer: an infinite loop passes the static check, so it runs in a
  subprocess with a 2s limit. Result: killed after 2.0s.
  The static check is a blocklist. It is not a sandbox, and the subprocess
  runs with your own permissions. The README lists a known way past it.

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
  $10,000 start, 0.25x Kelly sizing, orders cross the spread, 5 bps slippage.
  Fee per order: 0.07 x contracts x price x (1 - price), rounded up to the cent.

  Strategy           Brier  vs market  Signals  Fills  Positions  Won    Net P&L   Return  Max DD
  -----------------------------------------------------------------------------------------------
  market price      0.0828   baseline        -      -          -    -          -        -       -
  seed_strategy     0.0828    +0.0000        0      0          0    0      +0.00   +0.00%   0.00%
  fade_longshot     0.0826    -0.0002        3      1          1    1     +48.42   +0.48%   0.88%

  Brier: lower is better. 'vs market' below zero means better calibrated than the price.
  Signals: rows where the strategy asked to trade. Fills: orders that executed.
  A signal does not fill when the edge is under 2 cents after crossing the
  spread and paying the fee, when there is no quote, or when it would flip
  an open position.
  Positions: markets entered and held to settlement. P&L is net of fees.

How to read this
----------------
  seed_strategy: no trades. It needs forecast_high_f, which was
  withheld or is missing, so it passes on every row and echoes the price.
  fade_longshot: beat the market's Brier score by 0.0002
  and made $48.42 on 1 position (1 won, 3 signals, 1 fill).
  Do not read any of this as an edge. Sample size: 1 event. Markets in
  the same event settle on the same temperature reading, and the 185 rows
  are repeated looks at them. That is far too little independent evidence
  to show an edge in either direction, so no confidence interval or Sharpe
  ratio is reported.
  Nothing was fitted to this sample. The baseline's two parameters were fixed
  before its first run.
  What this demo shows is the harness: the static check rejects the unsafe
  examples above, a feature identical to a label is withheld, and results
  are scored against the market.
```
<!-- demo-output:end -->

A unit test compares this block with what the code prints, and CI runs `make demo` on every push, so the block cannot go stale.

### What you are looking at

**1. Safety gate.** The research loop runs code that a language model wrote. Before any of it runs, a static check walks the syntax tree and rejects blocked imports, builtins and attribute names. That includes file access through the allowed libraries: pandas and numpy are allowed imports, and without this rule a strategy could call `pd.read_parquet` on the labelled dataset and predict the answer. The seven rejected snippets are the kind of thing a model could plausibly produce. Code that passes runs in a separate Python process with a time limit, which is what stops the infinite loop. This is a filter for mistakes and lazy cheats. It is not a sandbox. See [Containment](#containment) for what gets past it.

**2. Data checks.** The harness counts independent events, not rows, and it withholds any feature that is identical to a label. The bundled sample has one: `forecast_high_f` equals the realized high on every row. A strategy that read it would look brilliant and be worthless. The harness did not discover this on its own. The leak was found by looking at the data by hand, and the check was written afterwards so the same leak cannot pass unnoticed again. The cause is a real bug in the data pipeline. It is listed under [Known limitations](#known-limitations).

**3. Backtest.** Each strategy is scored against the market's own price, using the [Brier score](https://en.wikipedia.org/wiki/Brier_score) (lower is better).

- `market price` is the reference. If you just believed the market, this is your score.
- `seed_strategy` is the starting point the research loop evolves from. It needs the weather forecast. With the forecast withheld it passes on every row and echoes the market price, which is why its score equals the market's and it makes no trades.
- `fade_longshot` is a simple baseline that uses prices only. It bets that contracts at 10 cents or less are overpriced and contracts at 90 cents or more are underpriced. It asked to trade three times. One order filled. One had less than 2 cents of edge left after crossing the bid-ask spread. The last was a YES order against an ask of $1.00, so there was nothing to buy.

### An honest reading of the result

The baseline made $48.42 on one bet and its Brier score was 0.0002 better than the market's. That is not evidence of an edge.

- The sample is one event: the Boston high temperature on one day in March 2026. All five markets settle on the same thermometer reading. The 185 rows are hourly looks at those five markets, not 185 independent trials.
- The one filled bet was a NO on a contract priced near 5 cents: 1,048 contracts at about 95 cents each, with a $3.46 fee. Bets like that win most of the time and lose about twenty times the gain when they lose. One win says nothing.
- The bet cleared the 2 cent minimum edge by a tenth of a cent after the fee. A slightly different fee assumption and it would not have been placed at all.
- A Brier difference of 0.0002 on one event is noise.
- Nothing was fitted. The baseline has two parameters (10 cents and one half). They are round numbers that were fixed before its first run on this sample.

What the demo does show is the evaluation harness: the static check rejects the unsafe examples, a feature identical to a label is withheld, orders pay the spread and a fee, and every result is compared with the market instead of with zero. A real claim would need hundreds of independent events and a holdout period. The research loop is built to split data by date for that reason, and this repo does not yet ship enough collected data to make such a claim.

---

## Architecture

```
backend/                        # FastAPI trading bot + autoresearch harness
└── app/
    ├── autoresearch/           # Research loop, static check, backtest simulator, demo
    ├── broker/                 # Kalshi API client + PaperBroker simulator
    ├── core/
    │   ├── strategies/         # 5 strategy modules (see status below)
    │   ├── math/               # Kelly, DEPO, HRP, Brier metrics
    │   └── risk/               # Circuit breakers
    ├── services/               # Trading engine, backtester, portfolio
    └── api/                    # REST + WebSocket endpoints
```

---

## Trading Strategies

These are the five strategy modules in the trading bot. Each row gives the idea and how much of it the code really does. None of them is a measured result, and none has been backtested on real data in this repo.

| Strategy | Idea | Status |
|----------|------|--------|
| **Longshot Bias** | Markets overprice extreme probabilities (YES at 97 cents and above). Fade them back toward the mean. | **Implemented, unit tested.** The fair-value shrink factor is a guess. The docstring says it is calibrated from historical data, but no calibration is in this repo. |
| **Avellaneda-Stoikov Market Making** | Quote both sides and earn the bid-ask spread, with a jump-diffusion adjustment near resolution. | **Implemented, no tests.** The quoting formula is coded. Volatility and order arrival rate are fixed constants, not estimates. Never run against a live order book. |
| **Nowcasting** | Use BLS and FRED data to estimate CPI, jobs and Fed rate outcomes before the official release. | **Placeholder.** There is no BLS or FRED code. What runs is mean reversion on the market's own recent prices. The branch for external data returns nothing. |
| **Cross-Market Arbitrage** | Trade price gaps between Kalshi and Polymarket on the same event. | **Partial, cannot fire.** The comparison and title matching are coded, but nothing in this repo fetches Polymarket prices, so it never produces a signal. |
| **LIP Optimizer** | Quote to earn Kalshi's Liquidity Incentive Program rewards. | **Partial.** It places a two-sided quote at a fixed target spread. There is no model of the reward itself, so nothing is optimized. |

All strategies extend `AbstractStrategy` and produce `Signal` objects. The trading engine sizes them with the Kelly criterion and DEPO portfolio optimization, behind circuit breakers.

<a id="what-is-tested"></a>
### What is tested

- **Tested:** the research harness (the loop's accept and reject logic with a stub model, the static check, the subprocess runner, the backtest simulator, the fee model, the leak check, the strategy history repo, the demo), the Kelly, DEPO, HRP and Brier math, and the Longshot Bias strategy.
- **Not tested:** the trading engine, the paper broker, the walk-forward backtest engine, the REST and WebSocket API, the Kalshi API client (one helper has a test), the data collector, the weather client, and the other four strategies.

The bot's API hosts were stale and have been updated to the ones the collector uses and Kalshi's API docs list. The market list call used to send `status=active`, which the API rejects, so the bot received no markets. It now sends `status=open`. Order placement and authentication have not been exercised.

---

## Autonomous Climate Quant Researcher

The `app/autoresearch/` module is an LLM-driven research loop. It is built to write, backtest and evolve trading strategies for Kalshi's daily temperature markets. As said at the top, it has not yet been run end to end with a real model.

```
┌──────────────────────────────────────────────────────────┐
│                     RESEARCH LOOP                         │
│                                                          │
│  Collect Kalshi data → Build dataset (Kalshi + weather)  │
│       ↓                                                  │
│  Withhold leaked features → Split by date                │
│       ↓                                                  │
│  Set the bar: better of starting strategy and market     │
│       ↓                                                  │
│  Prompt Claude → Extract code → Static check             │
│       ↓                                                  │
│  Run in a subprocess with a timeout → Score (Brier)      │
│       ↓                                                  │
│  Accept only if it beats the bar → Git commit            │
│       ↓                                                  │
│  Repeat for N iterations                                 │
└──────────────────────────────────────────────────────────┘
```

**Optimization target:** Brier score on a validation split. There is no Sharpe target or gate.

**The bar a candidate has to beat:** before the first iteration the loop scores two things on the validation split: the strategy it starts from, and the market's own price on the same rows. The better of the two is the bar. A candidate is accepted only if it runs without errors, places at least one trade, and scores strictly below the bar. Each accepted candidate becomes the new bar. A strategy that echoes the market can never be accepted.

**Early stop:** the loop stops when the best accepted candidate's Brier is 10% below the market's on the validation split (`AUTORESEARCH_TARGET_BRIER_SKILL`, an arbitrary default). The target is relative to the market on purpose. An earlier fixed target of 0.15 was worse than the market's own score on the sample (0.083), so the loop would have stopped at once. The loop also stops after 20 candidates in a row fail to beat the bar, or at the iteration limit.

**Failures are not plateaus:** if the model API errors, or the reply has no usable code, no candidate exists and nothing is scored. Three such iterations in a row stop the run with a failure and a non-zero exit code. They do not count toward the plateau.

**Anti-overfitting:** the data is split into train, validation and holdout by `target_date`. The loop never evaluates on holdout. Final evaluation is manual and one-shot.

**Leak check:** `app/autoresearch/dataset.py` flags any numeric feature that equals a label on every row. `evaluate`, `demo` and the research loop all withhold such features before a strategy sees the data. If one forecast feature is flagged, the whole forecast family is withheld. This is an exact-equality check and it is easy to get past. It misses a leaked value with noise added, a rounded or rescaled copy, a leak on only some of the rows, a leak in a text or date column, and any feature that is merely built from the outcome without being equal to it. It catches one blunt mistake. It does not show that a dataset is clean.

**Backtest simulator:** market orders cross the spread (YES pays the ask, NO pays one minus the bid), plus slippage and a fee. Sizing is fractional Kelly at the fill price plus the per-contract fee, capped at 10% of cash per order. Repeat buys add to a position. Profit and loss is net of fees.

**Fee model:** each order pays `0.07 x contracts x price x (1 - price)`, rounded up to the cent. That is 1.75 cents per contract at 50 cents and much less in the tails. How far this was checked: Kalshi's API docs give a worked example whose fee matches a 0.07 rate, and the public series endpoint reports the `quadratic` fee type with a multiplier of 1 for the two temperature series looked at. The fee schedule page itself could not be loaded when this was written, so the rate is inferred from that example. Check it before relying on it. An earlier version charged a flat 7 basis points of cost, which was far too low.

<a id="containment"></a>
**Containment (a filter, not a sandbox):** generated code goes through two layers.

1. A static check of the syntax tree. It is a blocklist: an import allow list, blocked builtins (`open`, `eval`, `exec`, `getattr` and others), blocked attribute names that do file or network I/O through pandas, numpy, scipy or scikit-learn (`read_*`, most `to_*`, `load`, `save*`, `fromfile`, `tofile`, `memmap`, `fetch_*` and others), any attribute that starts with an underscore, and attribute names that reach the standard library through an allowed module.
2. A separate Python process with a 60-second timeout and its own temporary working directory. This bounds runtime and keeps a crash out of the main process.

What this does not do:

- The subprocess runs as the same user, with the same file and network access. A temporary working directory hides nothing. The labelled dataset is readable by any code that gets past the static check.
- A blocklist cannot be complete. One way through is known and [pinned in the test suite](backend/app/tests/unit/test_sandbox_validator.py): scikit-learn's text vectorizers read files when built with `input="filename"`, and no blocked name appears in that code. The test shows the check passing it and the subprocess really reading a file. More routes like it almost certainly exist in libraries this large.
- So a strategy that passed the check is not proven honest. A score that looks too good should be treated as a possible cheat first.

Running code from an untrusted source needs real OS-level isolation: a container or a separate user, a read-only filesystem without the labels, and no network. This repo does not provide that.

---

## Known limitations

These are open problems. They are written down so that nobody has to find them the hard way.

1. **The research loop has never been run end to end.** Its logic is tested with a stub model. No real run, run log or generated strategy exists in this repo.
2. **The forecast feature is not a forecast.** `weather_client.get_forecast_for_date` reads the same Open-Meteo archive endpoint as the observations, so it returns what actually happened and `forecast_high_f` equals the realized high. The leak check withholds the forecast columns everywhere, including in the research loop. With them withheld, the seed strategy has nothing to work with, so a run today would only ever search over price features. The real fix is a source of forecasts as they were issued.
3. **The leak check is exact equality only.** See above for what it misses.
4. **The static check is not a sandbox.** See [Containment](#containment). A known bypass is pinned in the tests.
5. **Outcome labels assume threshold markets.** `prepare.py` labels a market YES when the temperature is at or above the strike. Kalshi's current temperature markets are mostly range buckets ("38 to 39 degrees"), where that rule is wrong. The bundled sample was built separately and its labels are consistent with bucket settlement: exactly one of the five buckets resolves YES.
6. **The seed strategy has the same blind spot.** It models "high at or above strike" and does not know about buckets.
7. **The bundled sample is one event.** It is enough to exercise the harness and nothing more.
8. **Sharpe is not meaningful here.** The evaluator still computes one internally, annualizing per-snapshot equity changes as if each snapshot were a trading day. No autoresearch command prints it and nothing gates on it.
9. **The fee rate is inferred, not read from the fee schedule.** See the fee model above. Maker fees and per-market fee multipliers are not modelled.
10. **Fills are simulated and optimistic in places.** There is no order book depth or market impact. When a row has a mid price but no bid or ask, the simulator fills at the mid.
11. **The collector cannot tell a zero bid from a missing one.** It stores both as missing. The pipeline used to turn a missing bid into 0 and a missing ask into 1. It now leaves them missing, and rows without a market price are left out of the Brier score for both the strategy and the market.
12. **Strategy output is not isolated from its own prints.** A strategy that prints to stdout breaks the result parsing and is scored as a failed run.

---

## AI tooling & techniques

- **Model:** Claude via the Anthropic API is meant to write the candidate strategy code on every research iteration. You choose the model id. There is no built-in default.
- **Closed-loop code generation with guardrails:** prompt, extract code, static check, backtest in a subprocess, accept or reject on score, git commit. Every evaluated candidate lands as a commit in a local history repo, and accepted ones are tagged.
- **Evals as the optimization target:** the loop optimizes a measured Brier score against a bar set by the market's own price, not a subjective judgment of the generated code.
- **Tested without the model:** the loop takes its client as a parameter, so the tests drive it with a stub that returns canned code. That is how the accept, reject and failure paths are covered with no network and no API key.

---

## Quickstart

### Prerequisites
- Python 3.11+

### Backend

```bash
cd backend

# Install dependencies
python3 -m venv .venv && source .venv/bin/activate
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
python3 -m venv .venv && source .venv/bin/activate
pip install -e backend pytest ruff
ruff check backend                                  # from the repo root
cd backend && pytest app/tests -q --strict-markers  # no keys or network needed
```

The research loop tests need the `git` command. See [What is tested](#what-is-tested) for coverage.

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

The full loop needs network access, an Anthropic API key and a model id. It has not been run end to end yet, so expect rough edges:

```bash
cd backend

# Step 1: Start collecting Kalshi temperature market data
python -m app.autoresearch collect
# Runs every 5 minutes, stores Parquet snapshots to data/autoresearch/kalshi_cache/

# Step 2: Run the optimization loop
export AUTORESEARCH_ANTHROPIC_API_KEY=sk-ant-...
export AUTORESEARCH_ANTHROPIC_MODEL=claude-sonnet-4-20250514   # or pass --model
python -m app.autoresearch run --iterations 100

# Step 3: Score the best strategy once on the holdout set
python -m app.autoresearch evaluate data/autoresearch/iterations/best_strategy.py
```

**Model:** there is no default model id in the code, because model ids go stale. Set `AUTORESEARCH_ANTHROPIC_MODEL` or pass `--model`. The id above is the one the code was written against. Check the provider's current model list before using it. Cost per iteration has not been measured.

`run` prints the starting strategy's score, the market's score, the bar, and whether any candidate beat it. It saves `best_strategy.py` only if one did. It exits non-zero if the run failed.

---

## Configuration

All settings are loaded from environment variables (prefix `AUTORESEARCH_` for the research module):

| Variable | Default | Description |
|----------|---------|-------------|
| `BROKER_MODE` | `paper` | `paper` / `demo` / `live` |
| `PAPER_INITIAL_BALANCE` | `10000` | Starting virtual balance |
| `AUTORESEARCH_ANTHROPIC_API_KEY` | (none) | Anthropic API key for the research loop |
| `AUTORESEARCH_ANTHROPIC_MODEL` | (none) | Model id for the research loop. Required for `run` |
| `AUTORESEARCH_MAX_ITERATIONS` | `1000` | Research loop iterations |
| `AUTORESEARCH_TARGET_BRIER_SKILL` | `0.10` | Stop when the best Brier is this fraction below the market's |
| `AUTORESEARCH_PLATEAU_PATIENCE` | `20` | Stop after this many candidates in a row fail to beat the bar |
| `AUTORESEARCH_LLM_MAX_CONSECUTIVE_FAILURES` | `3` | Stop with a failure after this many iterations with no usable model reply |
| `AUTORESEARCH_SANDBOX_TIMEOUT_SECONDS` | `60` | Max strategy execution time |
| `AUTORESEARCH_KALSHI_FEE_RATE` | `0.07` | Fee rate in `rate x contracts x price x (1 - price)` |
| `AUTORESEARCH_MAX_DAILY_SPEND` | `50.0` | Live trading daily cap (Phase 3). Not used by any code yet |

---

## Rollout Phases

| Phase | Description | Status |
|-------|-------------|--------|
| **Phase 1: Dry Run** | Run the research loop on collected data. Fix the forecast leak first (see Known limitations). | Not started. The harness is built and tested. The loop has not been run |
| **Phase 2: Paper Trading** | Best strategy runs on live feed, logs intended trades, no capital. | Planned |
| **Phase 3: Live ($50/day)** | Connect Kalshi API, cap daily exposure to $50 to monitor real-world slippage. | Planned |

---

## Key Files

| File | Purpose |
|------|---------|
| `backend/app/autoresearch/loop.py` | Orchestrator. Sets the bar, drives the LLM research loop |
| `backend/app/autoresearch/evaluate.py` | Backtesting engine. Runs strategies in a subprocess and simulates fills |
| `backend/app/autoresearch/sandbox.py` | Static check of generated code + subprocess runner with a timeout |
| `backend/app/autoresearch/scoring.py` | Market baseline, fee model, result type |
| `backend/app/autoresearch/dataset.py` | Prebuilt dataset loader and look-ahead leak check |
| `backend/app/autoresearch/demo.py` | The offline demo behind `make demo` |
| `backend/app/autoresearch/prepare.py` | Data pipeline. Merges Kalshi + Open-Meteo weather data |
| `backend/app/autoresearch/program.md` | LLM system prompt and strategy interface contract |
| `backend/app/autoresearch/strategies/` | Seed strategy and the `fade_longshot` baseline |
| `backend/app/core/strategies/` | Five strategy modules (one tested, two partial, one placeholder) |
| `backend/app/services/trading_engine.py` | Signal → Kelly sizing → circuit breaker → order. No tests |
| `backend/app/services/backtest_engine.py` | Walk-forward backtester. No tests |
| `backend/app/broker/paper_broker.py` | Paper trading simulator. Fills at the mid plus slippage. Charges no fees. No tests |
