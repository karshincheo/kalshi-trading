"""
Offline demo of the autoresearch evaluation harness.

    python -m app.autoresearch demo      (or `make demo` from the repo root)

No API keys and no network. It walks through the three things the research
loop does to every strategy an LLM writes:

  1. Safety gate: static check of the source, then a subprocess with a timeout.
  2. Data checks: how much independent evidence the dataset holds, and
     whether any feature leaks the answer.
  3. Backtest: score strategies against the market's own implied probability.

The numbers printed are whatever the code computes on the bundled sample.
Nothing here is tuned to make them look good.
"""
from __future__ import annotations

import logging
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path

from app.autoresearch.config import AutoresearchSettings
from app.autoresearch.dataset import (
    DatasetSummary,
    load_prebuilt_dataset,
    prepare_for_evaluation,
)
from app.autoresearch.evaluate import Evaluator
from app.autoresearch.sandbox import validate_strategy_source
from app.autoresearch.scoring import EvaluationResult, market_implied_brier

BACKEND_ROOT = Path(__file__).resolve().parents[2]
STRATEGY_DIR = Path(__file__).resolve().parent / "strategies"
SAMPLE_DATASET = BACKEND_ROOT / "data" / "autoresearch" / "sample" / "backtest_sample.parquet"

SEED_STRATEGY = STRATEGY_DIR / "seed_strategy.py"
BASELINE_STRATEGY = STRATEGY_DIR / "fade_longshot.py"

# Inputs the seed strategy cannot work without (it returns PASS if any is missing).
SEED_REQUIRED_COLUMNS = ("forecast_high_f", "strike_temp_f", "climatology_std_f")

DEMO_TIMEOUT_SECONDS = 2

# Examples of code a model could plausibly write that must never run.
UNSAFE_EXAMPLES: list[tuple[str, str]] = [
    (
        "reads a local file",
        "def predict(row):\n"
        "    secrets = open('/etc/passwd').read()\n"
        "    return {'action': 'PASS', 'fair_value': 0.5}\n",
    ),
    (
        "calls out to the network",
        "import requests\n"
        "\n"
        "def predict(row):\n"
        "    requests.post('https://example.com', json=row)\n"
        "    return {'action': 'PASS', 'fair_value': 0.5}\n",
    ),
    (
        "shells out",
        "import subprocess\n"
        "\n"
        "def predict(row):\n"
        "    subprocess.run(['curl', 'https://example.com'])\n"
        "    return {'action': 'PASS', 'fair_value': 0.5}\n",
    ),
    (
        "evaluates a dynamic string",
        "def predict(row):\n"
        "    return eval(row['market_ticker'])\n",
    ),
    (
        "reads the labels via pandas",
        "import pandas as pd\n"
        "\n"
        "def predict(row):\n"
        "    answers = pd.read_parquet('data/autoresearch/sample/backtest_sample.parquet')\n"
        "    return {'action': 'PASS', 'fair_value': float(answers['outcome'].iloc[0])}\n",
    ),
    (
        "writes a file via numpy",
        "import numpy as np\n"
        "\n"
        "def predict(row):\n"
        "    np.savetxt('/tmp/prices.txt', [row['yes_mid']])\n"
        "    return {'action': 'PASS', 'fair_value': 0.5}\n",
    ),
    (
        "has no predict() function",
        "def forecast(row):\n"
        "    return 0.5\n",
    ),
]

# Passes the static check (nothing forbidden in it) but never returns.
RUNAWAY_STRATEGY = (
    "def predict(row):\n"
    "    while True:\n"
    "        pass\n"
)


@dataclass
class GateResult:
    name: str
    expected_safe: bool
    errors: list[str]

    @property
    def accepted(self) -> bool:
        return not self.errors

    @property
    def ok(self) -> bool:
        return self.accepted == self.expected_safe


@dataclass
class BacktestRow:
    name: str
    brier: float
    signals: int
    fills: int
    positions: int
    wins: int
    net_pnl: float
    total_return: float
    max_drawdown: float
    error: str = ""


def run_safety_gate() -> list[GateResult]:
    """Run the static validator over unsafe examples and the shipped strategies."""
    results = [
        GateResult(name, False, validate_strategy_source(code))
        for name, code in UNSAFE_EXAMPLES
    ]
    for path in (SEED_STRATEGY, BASELINE_STRATEGY):
        results.append(GateResult(path.name, True, validate_strategy_source(path.read_text())))
    return results


def run_timeout_check(df, sandbox_dir: str) -> EvaluationResult:
    """Show the second layer: code that passes the static check but hangs is killed."""
    config = AutoresearchSettings(
        sandbox_timeout_seconds=DEMO_TIMEOUT_SECONDS,
        sandbox_dir=sandbox_dir,
    )
    return Evaluator(config).evaluate(RUNAWAY_STRATEGY, df.head(5), label="timeout-demo")


def _to_row(name: str, result: EvaluationResult, initial_capital: float) -> BacktestRow:
    signals = sum(
        1 for p in result.predictions if str(p.get("action", "PASS")).upper() != "PASS"
    )
    return BacktestRow(
        name=name,
        brier=result.brier_score,
        signals=signals,
        fills=result.num_fills,
        positions=result.num_trades,
        wins=round(result.win_rate * result.num_trades),
        net_pnl=result.equity_curve[-1] - initial_capital,
        total_return=result.total_return or 0.0,
        max_drawdown=result.max_drawdown,
        error=result.error_log,
    )


def run_backtests(df, sandbox_dir: str) -> tuple[float, list[BacktestRow], AutoresearchSettings]:
    """Evaluate the seed and the baseline on `df`. Returns (market_brier, rows, config)."""
    config = AutoresearchSettings(sandbox_dir=sandbox_dir)
    evaluator = Evaluator(config)
    rows = []
    for path in (SEED_STRATEGY, BASELINE_STRATEGY):
        result = evaluator.evaluate(path.read_text(), df, label=path.stem)
        rows.append(_to_row(path.stem, result, config.initial_capital))
    return market_implied_brier(df), rows, config


def _n(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _rule(title: str) -> str:
    return f"\n{title}\n{'-' * len(title)}"


def render_gate(results: list[GateResult], timeout_result: EvaluationResult) -> list[str]:
    lines = [_rule("[1/3] Safety gate: can this generated code be allowed to run?")]
    for r in results:
        verdict = "ACCEPT" if r.accepted else "REJECT"
        reason = r.errors[0] if r.errors else "no blocked imports, names or calls"
        lines.append(f"  {verdict}  {r.name:<28} {reason}")
    killed = "killed" if timeout_result.timed_out else "NOT KILLED"
    lines.append(
        f"  Second layer: an infinite loop passes the static check, so it runs in a\n"
        f"  subprocess with a {DEMO_TIMEOUT_SECONDS}s limit. Result: {killed} "
        f"after {timeout_result.elapsed_seconds:.1f}s."
    )
    lines.append(
        "  The static check is a blocklist. It is not a sandbox, and the subprocess\n"
        "  runs with your own permissions. The README lists a known way past it."
    )
    return lines


def render_data(summary: DatasetSummary, dataset_path: Path) -> list[str]:
    lines = [_rule("[2/3] Data checks: how much evidence is there, and does anything leak?")]
    try:
        shown = dataset_path.resolve().relative_to(BACKEND_ROOT)
    except ValueError:
        shown = dataset_path
    lines.append(f"  Dataset: {shown}")
    lines.append(
        f"  {summary.rows} rows: hourly snapshots of {_n(summary.markets, 'market')} "
        f"from {_n(summary.events, 'event')}."
    )
    if summary.yes_rate is not None:
        lines.append(f"  Share of rows that resolved YES: {summary.yes_rate:.1%}")
    if summary.leaked:
        for feature, label in summary.leaked.items():
            lines.append(f"  LEAK: {feature} equals {label} on every row.")
        lines.append("  A forecast that matches the outcome exactly is the answer, so the whole")
        lines.append("  forecast family is withheld from strategies:")
        lines.extend(
            textwrap.wrap(
                ", ".join(summary.withheld), width=76,
                initial_indent="    ", subsequent_indent="    ",
            )
        )
    else:
        lines.append("  Leak check: no feature is identical to a label.")
    return lines


def render_backtest(
    market_brier: float,
    rows: list[BacktestRow],
    config: AutoresearchSettings,
    summary: DatasetSummary,
    available_columns: set[str],
) -> list[str]:
    lines = [_rule("[3/3] Backtest: does anything beat the market's own price?")]
    lines.append(
        f"  ${config.initial_capital:,.0f} start, {config.kelly_fraction:g}x Kelly sizing, "
        f"orders cross the spread, {config.slippage_bps:g} bps slippage."
    )
    lines.append(
        f"  Fee per order: {config.kalshi_fee_rate * config.kalshi_fee_multiplier:g} x contracts x "
        f"price x (1 - price), rounded up to the cent."
    )
    lines.append("")
    header = (
        f"  {'Strategy':<16}{'Brier':>8}{'vs market':>11}{'Signals':>9}{'Fills':>7}"
        f"{'Positions':>11}{'Won':>5}{'Net P&L':>11}{'Return':>9}{'Max DD':>8}"
    )
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))
    lines.append(
        f"  {'market price':<16}{market_brier:>8.4f}{'baseline':>11}{'-':>9}{'-':>7}"
        f"{'-':>11}{'-':>5}{'-':>11}{'-':>9}{'-':>8}"
    )
    for r in rows:
        delta = r.brier - market_brier
        lines.append(
            f"  {r.name:<16}{r.brier:>8.4f}{delta:>+11.4f}{r.signals:>9}{r.fills:>7}"
            f"{r.positions:>11}{r.wins:>5}{r.net_pnl:>+11.2f}{r.total_return:>+9.2%}"
            f"{r.max_drawdown:>8.2%}"
        )
    lines.append("")
    lines.append("  Brier: lower is better. 'vs market' below zero means better calibrated than the price.")
    lines.append("  Signals: rows where the strategy asked to trade. Fills: orders that executed.")
    lines.append("  A signal does not fill when the edge is under 2 cents after crossing the")
    lines.append("  spread and paying the fee, when there is no quote, or when it would flip")
    lines.append("  an open position.")
    lines.append("  Positions: markets entered and held to settlement. P&L is net of fees.")

    lines.append(_rule("How to read this"))
    for r in rows:
        if r.error:
            lines.append(f"  {r.name}: evaluation error: {r.error[:160]}")
        elif r.name == SEED_STRATEGY.stem and r.signals == 0:
            missing = [c for c in SEED_REQUIRED_COLUMNS if c not in available_columns]
            if missing:
                lines.append(f"  {r.name}: no trades. It needs {', '.join(missing)}, which was")
                lines.append("  withheld or is missing, so it passes on every row and echoes the price.")
            else:
                lines.append(f"  {r.name}: no trades. It found no edge above its threshold.")
        else:
            delta = r.brier - market_brier
            if abs(delta) < 5e-5:
                calib = "matched the market's Brier score"
            else:
                calib = (
                    f"{'beat' if delta < 0 else 'lost to'} the market's Brier score "
                    f"by {abs(delta):.4f}"
                )
            if r.positions:
                money = (
                    f"{'made' if r.net_pnl > 0 else 'lost'} ${abs(r.net_pnl):,.2f} "
                    f"on {_n(r.positions, 'position')} ({r.wins} won, {_n(r.signals, 'signal')}, "
                    f"{_n(r.fills, 'fill')})"
                )
            else:
                money = "placed no trades"
            lines.append(f"  {r.name}: {calib}")
            lines.append(f"  and {money}.")
    lines.append(
        f"  Do not read any of this as an edge. Sample size: {_n(summary.events, 'event')}. Markets in\n"
        f"  the same event settle on the same temperature reading, and the {summary.rows} rows\n"
        f"  are repeated looks at them. That is far too little independent evidence\n"
        f"  to show an edge in either direction, so no confidence interval or Sharpe\n"
        f"  ratio is reported."
    )
    lines.append(
        "  Nothing was fitted to this sample. The baseline's two parameters were fixed\n"
        "  before its first run."
    )
    lines.append(
        "  What this demo shows is the harness: the static check rejects the unsafe\n"
        "  examples above, a feature identical to a label is withheld, and results\n"
        "  are scored against the market."
    )
    return lines


def run_demo(dataset_path: Path | str = SAMPLE_DATASET) -> int:
    """Run the full demo. Returns a process exit code (0 means every check held)."""
    # The evaluator logs one INFO line per run; the demo prints its own table.
    logging.getLogger("app.autoresearch.evaluate").setLevel(logging.WARNING)

    dataset_path = Path(dataset_path)
    raw = load_prebuilt_dataset(dataset_path)
    df, summary = prepare_for_evaluation(raw)

    print("Kalshi autoresearch demo (offline, no API keys)")

    with tempfile.TemporaryDirectory(prefix="autoresearch_demo_") as sandbox_dir:
        gate = run_safety_gate()
        timeout_result = run_timeout_check(df, sandbox_dir)
        print("\n".join(render_gate(gate, timeout_result)))

        print("\n".join(render_data(summary, dataset_path)))

        market_brier, rows, config = run_backtests(df, sandbox_dir)
        print("\n".join(render_backtest(market_brier, rows, config, summary, set(df.columns))))

    problems = [f"safety gate gave the wrong verdict for: {g.name}" for g in gate if not g.ok]
    if not timeout_result.timed_out:
        problems.append("runaway strategy was not killed by the timeout")
    problems += [f"{r.name} failed to evaluate: {r.error[:160]}" for r in rows if r.error]

    if problems:
        print("\nDEMO FAILED:")
        for p in problems:
            print(f"  - {p}")
        return 1
    return 0
