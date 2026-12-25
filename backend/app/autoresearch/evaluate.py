"""
Module B: Backtesting Engine.

Runs strategy code against historical rows in a subprocess (see sandbox.py),
simulates trades with its own small portfolio tracker, and computes metrics.

This module is immutable — the agent cannot modify it.
"""
from __future__ import annotations

import logging


from app.autoresearch.config import AutoresearchSettings
from app.autoresearch.prepare import AGENT_COLUMNS
from app.autoresearch.sandbox import execute_strategy, validate_strategy_source
from app.autoresearch.scoring import EvaluationResult, kalshi_taker_fee
from app.core.math.kelly import kelly_full, kelly_for_no
from app.core.math.metrics import (
    brier_score,
    compute_all_metrics,
)

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluates a strategy against a dataset, returning full metrics."""

    def __init__(self, config: AutoresearchSettings) -> None:
        self.config = config

    def evaluate(
        self,
        strategy_code: str,
        df,  # pd.DataFrame with both agent + label columns
        label: str = "val",
    ) -> EvaluationResult:
        """
        Run a strategy through the sandbox and score it.

        Args:
            strategy_code: Python source with predict(row) function.
            df: DataFrame with agent columns + outcome labels.
            label: Label for logging ("train" or "val").

        Returns:
            EvaluationResult with all metrics.
        """
        import pandas as pd

        # Validate source first
        errors = validate_strategy_source(strategy_code)
        if errors:
            return self._error_result(
                f"Validation failed: {'; '.join(errors)}"
            )

        # Prepare agent-visible rows (no labels)
        agent_cols = [c for c in AGENT_COLUMNS if c in df.columns]
        agent_df = df[agent_cols].copy()
        rows = agent_df.to_dict(orient="records")

        if not rows:
            return self._error_result("No data rows to evaluate.")

        # Execute in sandbox
        predictions, error_log, elapsed = execute_strategy(
            strategy_code,
            rows,
            timeout_seconds=self.config.sandbox_timeout_seconds,
            sandbox_dir=self.config.sandbox_dir,
        )

        if not predictions:
            return EvaluationResult(
                brier_score=1.0,
                sharpe_ratio=None,
                sortino_ratio=None,
                max_drawdown=0.0,
                win_rate=0.0,
                profit_factor=None,
                total_return=0.0,
                num_trades=0,
                elapsed_seconds=elapsed,
                error_log=error_log or "No predictions returned.",
                predictions=[],
                equity_curve=[self.config.initial_capital],
                timed_out="TIMEOUT" in (error_log or ""),
            )

        # Simulate trading
        equity_curve, trade_pnls, num_fills = self._simulate_trades(predictions, df)

        # Compute Brier score on rows where the outcome is known. When the
        # frame has a market price column, rows with no price are skipped
        # too, so the strategy is scored on exactly the rows that
        # scoring.market_implied_brier uses for the market.
        has_price = "implied_prob" in df.columns
        pred_probs = []
        outcomes = []
        invalid_fair_values = 0
        for i, pred in enumerate(predictions):
            if i < len(df):
                outcome = df.iloc[i].get("outcome")
                priced = not has_price or pd.notna(df.iloc[i].get("implied_prob"))
                if pd.notna(outcome) and priced:
                    fair_value = self._as_probability(pred.get("fair_value", 0.5))
                    if fair_value is None:
                        invalid_fair_values += 1
                        fair_value = 0.5
                    pred_probs.append(fair_value)
                    outcomes.append(int(outcome))

        bs = brier_score(pred_probs, outcomes) if pred_probs else 1.0
        if invalid_fair_values:
            # Reported as an error so the result does not count as a pass.
            note = (
                f"{invalid_fair_values} row(s) returned a fair_value that is not "
                f"a number between 0 and 1. They were scored as 0.5."
            )
            error_log = f"{error_log}\n{note}" if error_log else note

        # Compute trading metrics
        metrics = compute_all_metrics(equity_curve, trade_pnls)

        n_trades = len(trade_pnls)
        n_actions = sum(
            1 for p in predictions if p.get("action", "PASS") != "PASS"
        )

        logger.info(
            "[%s] Brier=%.4f Trades=%d Actions=%d Time=%.1fs",
            label, bs, n_trades, n_actions, elapsed,
        )

        return EvaluationResult(
            brier_score=bs,
            sharpe_ratio=metrics["sharpe_ratio"],
            sortino_ratio=metrics["sortino_ratio"],
            max_drawdown=metrics["max_drawdown"],
            win_rate=metrics["win_rate"],
            profit_factor=metrics["profit_factor"],
            total_return=metrics["total_return"],
            num_trades=n_trades,
            elapsed_seconds=elapsed,
            error_log=error_log or "",
            predictions=predictions,
            equity_curve=equity_curve,
            timed_out=False,
            num_fills=num_fills,
        )

    def _simulate_trades(
        self,
        predictions: list[dict],
        df,  # pd.DataFrame
    ) -> tuple[list[float], list[float], int]:
        """
        Simulate trades through a lightweight portfolio tracker.

        Fill model: a market order crosses the spread. BUY_YES pays the YES
        ask and BUY_NO pays 1 - YES bid, plus slippage. If a quote is missing
        the mid is used instead, which is optimistic. Sizing (Kelly) is done
        at the fill price plus the per-contract fee, so an edge that only
        exists at the mid, or that the fee eats, does not get traded.

        Mark to market uses the last mid seen for each held market, by row
        position. The frame's index labels are never used, so a split that
        keeps its original index gives the same curve as a fresh one.

        Repeat buys in the same market add to the position. A buy on the
        opposite side of an open position is skipped (no netting).

        Returns (equity_curve, trade_pnls, num_fills). One entry in
        trade_pnls per market held to settlement, net of fees. num_fills
        counts orders that actually executed.
        """
        import pandas as pd

        capital = self.config.initial_capital
        cash = capital
        positions = {}  # ticker -> {side, count, avg_cost, fees}
        last_mid = {}  # ticker -> latest usable mid at or before the current row
        equity_curve = [capital]
        trade_pnls = []
        num_fills = 0
        slippage = self.config.slippage_bps / 10000
        fee_rate = self.config.kalshi_fee_rate * self.config.kalshi_fee_multiplier

        for i, pred in enumerate(predictions):
            row = df.iloc[i] if i < len(df) else None
            ticker = row.get("market_ticker", f"row_{i}") if row is not None else None
            if row is not None:
                mid = row.get("yes_mid")
                if mid is not None and not pd.isna(mid):
                    last_mid[ticker] = float(mid)

            action = str(pred.get("action", "PASS")).upper()
            if action not in ("BUY_YES", "BUY_NO") or row is None:
                equity_curve.append(cash + self._position_value(positions, last_mid))
                continue

            fair_value = self._as_probability(pred.get("fair_value", 0.5))
            if fair_value is None:  # nothing to size a trade on
                equity_curve.append(cash + self._position_value(positions, last_mid))
                continue
            side = "yes" if action == "BUY_YES" else "no"

            held = positions.get(ticker)
            quote = self._touch_price(row, side)
            if quote is None or (held is not None and held["side"] != side):
                equity_curve.append(cash + self._position_value(positions, last_mid))
                continue

            fill_price = min(quote + slippage, 0.99)
            # Size on the all-in cost of one contract, fee included.
            all_in_price = min(fill_price + fee_rate * fill_price * (1.0 - fill_price), 0.99)
            sizing = {
                "bankroll": cash,
                "fraction": self.config.kelly_fraction,
                "min_edge": 0.02,
                "max_position_pct": 0.10,
            }
            if side == "yes":
                kelly = kelly_full(p_true=fair_value, market_price=all_in_price, **sizing)
            else:
                kelly = kelly_for_no(p_true_yes=fair_value, no_market_price=all_in_price, **sizing)
            contracts = kelly.recommended_contracts
            if contracts > 0:
                cost = contracts * fill_price
                fee = kalshi_taker_fee(
                    contracts,
                    fill_price,
                    rate=self.config.kalshi_fee_rate,
                    multiplier=self.config.kalshi_fee_multiplier,
                    round_to=self.config.kalshi_fee_round_to,
                )
                if cost + fee <= cash:
                    cash -= cost + fee
                    num_fills += 1
                    if held is None:
                        positions[ticker] = {
                            "side": side,
                            "count": contracts,
                            "avg_cost": fill_price,
                            "fees": fee,
                        }
                    else:
                        total = held["count"] + contracts
                        held["avg_cost"] = (
                            held["avg_cost"] * held["count"] + cost
                        ) / total
                        held["count"] = total
                        held["fees"] += fee

            equity_curve.append(cash + self._position_value(positions, last_mid))

        # Settle all remaining positions at outcome
        for ticker, pos in list(positions.items()):
            # Find the last row for this ticker to get outcome
            ticker_rows = df[df["market_ticker"] == ticker]
            if ticker_rows.empty:
                continue
            outcome = ticker_rows.iloc[-1].get("outcome")
            if pd.isna(outcome):
                continue

            count = pos["count"]

            if pos["side"] == "yes":
                payout = count * 1.0 if outcome == 1 else 0.0
            else:
                payout = count * 1.0 if outcome == 0 else 0.0

            pnl = payout - count * pos["avg_cost"] - pos["fees"]
            trade_pnls.append(pnl)
            cash += payout

        equity_curve.append(cash)
        return equity_curve, trade_pnls, num_fills

    @staticmethod
    def _as_probability(value) -> float | None:
        """`value` as a float in [0, 1], or None if it is not one."""
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if number != number or not (0.0 <= number <= 1.0):
            return None
        return number

    @staticmethod
    def _touch_price(row, side: str) -> float | None:
        """
        Price a market order would pay for one contract, before slippage.

        YES is bought at the YES ask. NO is bought at 1 - YES bid. Falls back
        to the mid when the quote is missing. Returns None when there is no
        tradable price (for example a NO order against a zero bid).
        """
        import pandas as pd

        def _num(key):
            value = row.get(key)
            return None if value is None or pd.isna(value) else float(value)

        mid = _num("yes_mid")
        if side == "yes":
            ask = _num("yes_ask")
            price = ask if ask is not None else mid
        else:
            bid = _num("yes_bid")
            price = 1.0 - bid if bid is not None else (1.0 - mid if mid is not None else None)
        if price is None or not (0.0 < price < 1.0):
            return None
        return price

    @staticmethod
    def _position_value(positions: dict, last_mid: dict) -> float:
        """
        Mark open positions at the last mid seen for each market.

        A position whose market has shown no usable mid yet is carried at
        cost.
        """
        value = 0.0
        for ticker, pos in positions.items():
            mid = last_mid.get(ticker)
            if mid is None:
                value += pos["count"] * pos["avg_cost"]
            elif pos["side"] == "yes":
                value += pos["count"] * mid
            else:
                value += pos["count"] * (1.0 - mid)
        return value

    def _error_result(self, msg: str) -> EvaluationResult:
        return EvaluationResult(
            brier_score=1.0,
            sharpe_ratio=None,
            sortino_ratio=None,
            max_drawdown=0.0,
            win_rate=0.0,
            profit_factor=None,
            total_return=0.0,
            num_trades=0,
            elapsed_seconds=0.0,
            error_log=msg,
            predictions=[],
            equity_curve=[self.config.initial_capital],
            timed_out=False,
        )
