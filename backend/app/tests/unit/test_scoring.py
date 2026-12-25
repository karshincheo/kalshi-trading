"""Unit tests for the fee model and the market baseline."""

import pandas as pd
import pytest

from app.autoresearch.scoring import kalshi_taker_fee, market_implied_brier


class TestKalshiTakerFee:
    def test_matches_the_worked_example_in_kalshis_api_docs(self):
        # "Fee Rounding" page: one contract at $0.055 has a model fee of
        # $0.00363825. That is 0.07 * 0.055 * 0.945.
        assert kalshi_taker_fee(1, 0.055, round_to=0) == pytest.approx(0.00363825, abs=1e-12)

    def test_fee_peaks_at_fifty_cents(self):
        assert kalshi_taker_fee(100, 0.50) == pytest.approx(1.75)
        assert kalshi_taker_fee(100, 0.10) == pytest.approx(0.63)
        assert kalshi_taker_fee(100, 0.90) == pytest.approx(0.63)

    def test_rounds_up_to_the_cent(self):
        # 0.07 * 3 * 0.26 * 0.74 = 0.040404
        assert kalshi_taker_fee(3, 0.26) == pytest.approx(0.05)
        # 0.07 * 1 * 0.05 * 0.95 = 0.003325: even one contract pays a cent
        assert kalshi_taker_fee(1, 0.05) == pytest.approx(0.01)

    def test_an_exact_cent_amount_is_not_rounded_up_again(self):
        # 0.07 * 100 * 0.50 * 0.50 = 1.75 exactly
        assert kalshi_taker_fee(100, 0.50) == 1.75

    def test_multiplier_scales_the_fee(self):
        assert kalshi_taker_fee(100, 0.50, multiplier=0.5) == pytest.approx(0.88)

    @pytest.mark.parametrize("contracts, price", [(0, 0.5), (-5, 0.5), (10, 0.0), (10, 1.0)])
    def test_nothing_to_charge(self, contracts, price):
        assert kalshi_taker_fee(contracts, price) == 0.0

    def test_far_larger_than_the_flat_seven_basis_points_it_replaced(self):
        cost = 100 * 0.50
        assert kalshi_taker_fee(100, 0.50) > 40 * (cost * 7 / 10_000)


class TestMarketImpliedBrier:
    def test_direct_calculation(self):
        df = pd.DataFrame({"implied_prob": [0.8, 0.3], "outcome": [1.0, 0.0]})
        assert market_implied_brier(df) == pytest.approx((0.04 + 0.09) / 2)

    def test_unpriced_and_unsettled_rows_are_skipped(self):
        df = pd.DataFrame({
            "implied_prob": [0.8, None, 0.3],
            "outcome": [1.0, 1.0, None],
        })
        assert market_implied_brier(df) == pytest.approx(0.04)

    def test_none_when_there_is_nothing_to_score(self):
        assert market_implied_brier(pd.DataFrame({"outcome": [1.0]})) is None
        assert market_implied_brier(pd.DataFrame({"implied_prob": [0.5], "outcome": [None]})) is None
