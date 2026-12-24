"""Unit tests for the backtest simulator and the evaluator's safety path.

The simulator tests call `_simulate_trades` directly with hand-built frames,
so the expected numbers can be worked out by hand.
"""

import pandas as pd
import pytest

from app.autoresearch.config import AutoresearchSettings
from app.autoresearch.evaluate import Evaluator


def make_evaluator(tmp_path, **overrides) -> Evaluator:
    settings = {
        "initial_capital": 10_000.0,
        "kelly_fraction": 0.25,
        "slippage_bps": 0.0,
        "kalshi_fee_bps": 0.0,
        "sandbox_dir": str(tmp_path / "sandbox"),
    }
    settings.update(overrides)
    return Evaluator(AutoresearchSettings(**settings))


def frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def quote(ticker="MKT-A", bid=0.38, ask=0.40, mid=0.39, outcome=1.0) -> dict:
    return {
        "market_ticker": ticker,
        "yes_bid": bid,
        "yes_ask": ask,
        "yes_mid": mid,
        "implied_prob": mid,
        "outcome": outcome,
    }


def buy(action: str, fair_value: float) -> dict:
    return {"action": action, "fair_value": fair_value, "confidence": 0.5, "limit_price": None}


PASS = {"action": "PASS", "fair_value": 0.5, "confidence": 0.0, "limit_price": None}


class TestFills:
    def test_buy_yes_fills_at_the_ask_not_the_mid(self, tmp_path):
        ev = make_evaluator(tmp_path)
        df = frame([quote(bid=0.38, ask=0.40, mid=0.39, outcome=1.0)])
        equity, pnls, fills = ev._simulate_trades([buy("BUY_YES", 0.60)], df)

        # Kelly at the 0.40 ask: (0.60 - 0.40) / 0.60 * 0.25 = 8.33% of 10,000
        # = 833.33 dollars = 2083 contracts. Each wins 0.60.
        assert fills == 1
        assert pnls == [pytest.approx(2083 * 0.60)]
        assert equity[-1] == pytest.approx(10_000 + 2083 * 0.60)

    def test_buy_no_fills_at_one_minus_the_bid(self, tmp_path):
        ev = make_evaluator(tmp_path)
        df = frame([quote(bid=0.60, ask=0.64, mid=0.62, outcome=0.0)])
        equity, pnls, fills = ev._simulate_trades([buy("BUY_NO", 0.20)], df)

        # NO costs 1 - 0.60 = 0.40 and our P(NO) is 0.80.
        # Kelly: (0.80 - 0.40) / 0.60 * 0.25 = 16.7%, capped at 10% = 1000 dollars
        # = 2500 contracts. Each wins 0.60.
        assert fills == 1
        assert pnls == [pytest.approx(2500 * 0.60)]

    def test_edge_that_only_exists_at_the_mid_is_not_traded(self, tmp_path):
        ev = make_evaluator(tmp_path)
        # Fair value 0.45 beats the 0.40 mid by 5 cents, but the ask is 0.44.
        df = frame([quote(bid=0.36, ask=0.44, mid=0.40, outcome=1.0)])
        equity, pnls, fills = ev._simulate_trades([buy("BUY_YES", 0.45)], df)
        assert fills == 0
        assert pnls == []
        assert equity[-1] == pytest.approx(10_000)

    def test_no_order_against_a_zero_bid_or_a_one_dollar_ask(self, tmp_path):
        ev = make_evaluator(tmp_path)
        df = frame([
            quote(ticker="A", bid=0.0, ask=0.02, mid=0.01, outcome=0.0),
            quote(ticker="B", bid=0.97, ask=1.0, mid=0.98, outcome=1.0),
        ])
        preds = [buy("BUY_NO", 0.001), buy("BUY_YES", 0.999)]
        equity, pnls, fills = ev._simulate_trades(preds, df)
        assert fills == 0
        assert equity[-1] == pytest.approx(10_000)

    def test_missing_quote_falls_back_to_the_mid(self, tmp_path):
        ev = make_evaluator(tmp_path)
        df = frame([{"market_ticker": "A", "yes_mid": 0.40, "outcome": 1.0}])
        equity, pnls, fills = ev._simulate_trades([buy("BUY_YES", 0.60)], df)
        assert fills == 1
        assert pnls == [pytest.approx(2083 * 0.60)]

    def test_slippage_and_fees_reduce_pnl(self, tmp_path):
        clean = make_evaluator(tmp_path)
        costly = make_evaluator(tmp_path, slippage_bps=5.0, kalshi_fee_bps=7.0)
        df = frame([quote(outcome=1.0)])
        _, clean_pnls, _ = clean._simulate_trades([buy("BUY_YES", 0.60)], df)
        _, costly_pnls, _ = costly._simulate_trades([buy("BUY_YES", 0.60)], df)
        assert costly_pnls[0] < clean_pnls[0]


class TestPositionAccounting:
    def test_repeat_buys_add_to_the_position(self, tmp_path):
        """Regression: a second buy used to replace the first position while
        still charging cash for both, so money silently vanished."""
        ev = make_evaluator(tmp_path)
        df = frame([quote(outcome=1.0), quote(outcome=1.0)])
        equity, pnls, fills = ev._simulate_trades([buy("BUY_YES", 0.60)] * 2, df)

        # First fill: 2083 contracts at 0.40, leaving 9166.80 cash.
        # Second fill: 8.33% of 9166.80 = 763.90 dollars = 1909 contracts.
        total = 2083 + 1909
        assert fills == 2
        assert len(pnls) == 1  # one market, one settled position
        assert pnls[0] == pytest.approx(total * 0.60)
        assert equity[-1] == pytest.approx(10_000 + total * 0.60)

    @pytest.mark.parametrize("outcome", [0.0, 1.0])
    def test_final_cash_equals_start_plus_net_pnl(self, tmp_path, outcome):
        """Cash conservation, fees included, across several markets."""
        ev = make_evaluator(tmp_path, slippage_bps=5.0, kalshi_fee_bps=7.0)
        df = frame([
            quote(ticker="A", outcome=outcome),
            quote(ticker="B", bid=0.70, ask=0.72, mid=0.71, outcome=outcome),
            quote(ticker="A", outcome=outcome),
            quote(ticker="B", bid=0.70, ask=0.72, mid=0.71, outcome=outcome),
        ])
        preds = [buy("BUY_YES", 0.60), buy("BUY_NO", 0.50), buy("BUY_YES", 0.60), PASS]
        equity, pnls, fills = ev._simulate_trades(preds, df)
        assert fills == 3
        assert len(pnls) == 2
        assert equity[-1] == pytest.approx(10_000 + sum(pnls))

    def test_opposite_side_order_is_skipped(self, tmp_path):
        ev = make_evaluator(tmp_path)
        df = frame([quote(outcome=1.0), quote(outcome=1.0)])
        preds = [buy("BUY_YES", 0.60), buy("BUY_NO", 0.10)]
        equity, pnls, fills = ev._simulate_trades(preds, df)
        assert fills == 1
        assert pnls == [pytest.approx(2083 * 0.60)]

    def test_losing_position_loses_its_cost(self, tmp_path):
        ev = make_evaluator(tmp_path)
        df = frame([quote(outcome=0.0)])
        equity, pnls, fills = ev._simulate_trades([buy("BUY_YES", 0.60)], df)
        assert pnls == [pytest.approx(-2083 * 0.40)]
        assert equity[-1] == pytest.approx(10_000 - 2083 * 0.40)

    def test_pass_and_unknown_actions_do_nothing(self, tmp_path):
        ev = make_evaluator(tmp_path)
        df = frame([quote(), quote()])
        preds = [PASS, {"action": "SELL_EVERYTHING", "fair_value": 0.9}]
        equity, pnls, fills = ev._simulate_trades(preds, df)
        assert fills == 0
        assert equity == [10_000.0] * 4


class TestEvaluatorSafetyPath:
    """End to end through the real subprocess sandbox."""

    def test_rejected_code_is_never_executed(self, tmp_path):
        ev = make_evaluator(tmp_path)
        marker = tmp_path / "ran.txt"
        code = (
            "def predict(row):\n"
            f"    open({str(marker)!r}, 'w').write('x')\n"
            "    return {'action': 'PASS', 'fair_value': 0.5}\n"
        )
        result = ev.evaluate(code, frame([quote()]))
        assert "Validation failed" in result.error_log
        assert "open()" in result.error_log
        assert not result.passed
        assert not marker.exists()
        assert not (tmp_path / "sandbox").exists()  # sandbox was never set up

    def test_runaway_strategy_is_killed_by_the_timeout(self, tmp_path):
        ev = make_evaluator(tmp_path, sandbox_timeout_seconds=1)
        code = "def predict(row):\n    while True:\n        pass\n"
        result = ev.evaluate(code, frame([quote()]))
        assert result.timed_out
        assert not result.passed
        assert result.num_trades == 0

    def test_strategy_never_sees_label_columns(self, tmp_path):
        """A strategy that trades on `outcome` gets nothing: labels are stripped."""
        ev = make_evaluator(tmp_path)
        code = (
            "def predict(row):\n"
            "    seen = [k for k in ('outcome', 'actual_high_f') if k in row]\n"
            "    return {'action': 'BUY_YES' if seen else 'PASS', 'fair_value': 0.99 if seen else 0.5}\n"
        )
        df = frame([dict(quote(), actual_high_f=70.0)])
        result = ev.evaluate(code, df)
        assert result.error_log == ""
        assert result.num_fills == 0
        assert [p["action"] for p in result.predictions] == ["PASS"]

    def test_valid_strategy_round_trip_scores_brier(self, tmp_path):
        ev = make_evaluator(tmp_path)
        code = "def predict(row):\n    return {'action': 'PASS', 'fair_value': 0.75}\n"
        df = frame([quote(outcome=1.0), quote(outcome=0.0)])
        result = ev.evaluate(code, df)
        # ((0.75 - 1)^2 + (0.75 - 0)^2) / 2
        assert result.brier_score == pytest.approx((0.0625 + 0.5625) / 2)
        assert result.num_trades == 0
