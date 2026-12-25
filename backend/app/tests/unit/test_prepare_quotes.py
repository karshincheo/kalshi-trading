"""Tests for quote handling and the date split in the data pipeline."""

import math
from datetime import date, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from app.autoresearch.config import AutoresearchSettings
from app.autoresearch.prepare import DataPipeline, quote_fields


class TestQuoteFields:
    def test_full_quote(self):
        bid, ask, mid, spread = quote_fields({"yes_bid": 0.38, "yes_ask": 0.42, "yes_mid": 0.40})
        assert (bid, ask, mid) == (0.38, 0.42, 0.40)
        assert spread == pytest.approx(0.04)

    def test_mid_is_derived_when_both_sides_exist(self):
        _, _, mid, _ = quote_fields({"yes_bid": 0.38, "yes_ask": 0.42})
        assert mid == pytest.approx(0.40)

    @pytest.mark.parametrize("snap", [
        {"yes_ask": 0.42},
        {"yes_bid": None, "yes_ask": 0.42},
        {"yes_bid": float("nan"), "yes_ask": 0.42},
    ])
    def test_missing_bid_stays_missing(self, snap):
        """Regression: a missing bid became 0, which made up a 21 cent mid
        and a 42 cent spread here."""
        bid, ask, mid, spread = quote_fields(snap)
        assert math.isnan(bid) and math.isnan(mid) and math.isnan(spread)
        assert ask == 0.42

    def test_missing_ask_stays_missing(self):
        """Regression: a missing ask became 1.00."""
        bid, ask, mid, spread = quote_fields({"yes_bid": 0.38, "yes_ask": None})
        assert bid == 0.38
        assert math.isnan(ask) and math.isnan(mid) and math.isnan(spread)

    def test_empty_snapshot_is_not_a_fifty_cent_market(self):
        assert all(math.isnan(v) for v in quote_fields({}))

    def test_a_real_zero_bid_is_kept(self):
        bid, _, mid, _ = quote_fields({"yes_bid": 0.0, "yes_ask": 0.02})
        assert bid == 0.0 and mid == pytest.approx(0.01)

    def test_works_on_a_pandas_row(self):
        row = pd.Series({"yes_bid": 0.10, "yes_ask": None, "yes_mid": 0.12})
        bid, ask, mid, _ = quote_fields(row)
        assert bid == 0.10 and math.isnan(ask) and mid == 0.12


class TestSplit:
    def frame(self, days=10):
        start = date(2026, 3, 1)
        return pd.DataFrame({
            "target_date": [start + timedelta(days=d) for d in range(days) for _ in range(3)],
            "value": range(days * 3),
        })

    def split(self, df):
        stub = SimpleNamespace(config=AutoresearchSettings())
        return DataPipeline.split(stub, df)

    def test_split_is_chronological_and_complete(self):
        df = self.frame()
        train, val, holdout = self.split(df)
        assert len(train) + len(val) + len(holdout) == len(df)
        assert train["target_date"].max() < val["target_date"].min()
        assert val["target_date"].max() < holdout["target_date"].min()

    def test_each_split_has_a_fresh_index(self):
        """Regression: splits kept the full frame's index labels, which the
        simulator then compared with row positions."""
        for part in self.split(self.frame()):
            assert list(part.index) == list(range(len(part)))

    def test_too_few_dates_gives_no_validation_split(self):
        train, val, holdout = self.split(self.frame(days=2))
        assert len(train) == 6 and val.empty and holdout.empty
