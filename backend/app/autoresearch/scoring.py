"""Brier score and composite metrics for the autoresearch loop."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from app.core.math.metrics import (
    brier_score,
    compute_all_metrics,
)


def brier_skill_score(brier: float, brier_ref: float) -> Optional[float]:
    """
    Brier Skill Score: 1 - (brier / brier_ref).

    brier_ref is typically the climatological baseline (always predicting
    the historical base rate). BSS > 0 means the model beats climatology.
    """
    if brier_ref == 0:
        return None
    return 1.0 - (brier / brier_ref)


def market_implied_brier(df) -> Optional[float]:
    """
    Brier score of the market's own price on the labelled rows of `df`.

    This is the number every strategy has to beat. Returns None when the
    frame has no rows with both a price and an outcome.
    """
    if "implied_prob" not in df.columns or "outcome" not in df.columns:
        return None
    scored = df.dropna(subset=["implied_prob", "outcome"])
    if scored.empty:
        return None
    return float(((scored["implied_prob"] - scored["outcome"]) ** 2).mean())


def kalshi_taker_fee(
    contracts: float,
    price: float,
    rate: float = 0.07,
    multiplier: float = 1.0,
    round_to: float = 0.01,
) -> float:
    """
    Trading fee in dollars for one taker order.

        fee = rate * multiplier * contracts * price * (1 - price)

    rounded up to a multiple of `round_to`. The fee is largest at 50 cents
    (1.75 cents per contract at the default rate) and small in the tails.

    Where the numbers come from, checked in December 2026:
      - Kalshi's API docs ("Fee Rounding") give a worked example in which one
        contract at $0.055 has a model fee of $0.00363825. That equals
        0.07 * 0.055 * 0.945, which is where the 0.07 rate comes from.
      - The public series endpoint reports fee_type "quadratic" and
        fee_multiplier 1 for the two daily temperature series looked at
        (KXHIGHNY and KXHIGHTBOS).
      - The fee schedule page itself could not be loaded, so the rate is
        inferred from the worked example and not read from the schedule.
        Some markets use other multipliers or add maker fees.

    Rounding: the docs say a fill's fee is rounded so the balance lands on
    $0.01 for accounts held through a broker and on $0.0001 for direct
    accounts. The default here rounds up to the cent, which is never less
    than what a direct account pays.
    """
    if contracts <= 0 or not (0.0 < price < 1.0):
        return 0.0
    raw = rate * multiplier * contracts * price * (1.0 - price)
    if round_to <= 0:
        return raw
    return round(math.ceil(raw / round_to - 1e-9) * round_to, 6)


@dataclass
class EvaluationResult:
    """Full result of evaluating a strategy iteration."""

    brier_score: float
    sharpe_ratio: Optional[float]
    sortino_ratio: Optional[float]
    max_drawdown: float
    win_rate: float
    profit_factor: Optional[float]
    total_return: Optional[float]
    num_trades: int
    elapsed_seconds: float
    error_log: str
    predictions: list  # list of dicts
    equity_curve: list  # list of floats
    timed_out: bool = False
    num_fills: int = 0  # orders that executed (a signal can fail to fill)

    @property
    def passed(self) -> bool:
        """Strategy passed if no errors, didn't time out, and traded."""
        return (
            not self.timed_out
            and not self.error_log
            and self.num_trades > 0
        )


def compute_autoresearch_metrics(
    predictions: list[float],
    outcomes: list[int],
    equity_curve: list[float],
    trade_pnls: list[float],
) -> dict:
    """Compute all metrics including Brier score."""
    base = compute_all_metrics(equity_curve, trade_pnls)
    base["brier_score"] = brier_score(predictions, outcomes)
    return base
