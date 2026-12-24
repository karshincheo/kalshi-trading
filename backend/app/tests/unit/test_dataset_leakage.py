"""Unit tests for prebuilt dataset loading and the look-ahead leak check."""

import numpy as np
import pandas as pd

from app.autoresearch.dataset import (
    find_leaked_features,
    load_prebuilt_dataset,
    prepare_for_evaluation,
    summarize,
    withhold_leaked_features,
)
from app.autoresearch.demo import SAMPLE_DATASET


def honest_frame(n: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    actual = 60 + rng.normal(0, 5, n)
    return pd.DataFrame({
        "market_ticker": [f"M{i % 4}" for i in range(n)],
        "city": "BOS",
        "target_date": [f"2026-03-{1 + i % 5:02d}" for i in range(n)],
        "strike_temp_f": 60.0,
        "yes_mid": 0.5,
        "implied_prob": 0.5,
        "forecast_high_f": actual + rng.normal(0, 2, n),  # a real forecast has error
        "forecast_low_f": actual - 15,
        "forecast_vs_strike": 0.0,
        "actual_high_f": actual,
        "outcome": (actual >= 60).astype(float),
    })


class TestFindLeakedFeatures:
    def test_honest_forecast_is_not_flagged(self):
        assert find_leaked_features(honest_frame()) == {}

    def test_forecast_equal_to_actual_is_flagged(self):
        df = honest_frame()
        df["forecast_high_f"] = df["actual_high_f"]
        assert find_leaked_features(df) == {"forecast_high_f": "actual_high_f"}

    def test_feature_equal_to_outcome_is_flagged(self):
        df = honest_frame()
        df["implied_prob"] = df["outcome"]
        assert find_leaked_features(df) == {"implied_prob": "outcome"}

    def test_one_differing_row_is_enough_to_clear_a_feature(self):
        df = honest_frame()
        df["forecast_high_f"] = df["actual_high_f"]
        df.loc[3, "forecast_high_f"] += 0.5
        assert find_leaked_features(df) == {}

    def test_rows_with_missing_labels_are_ignored(self):
        df = honest_frame()
        df["forecast_high_f"] = df["actual_high_f"]
        df.loc[:5, "actual_high_f"] = np.nan  # unsettled markets
        assert find_leaked_features(df) == {"forecast_high_f": "actual_high_f"}

    def test_no_labels_means_nothing_to_compare(self):
        df = honest_frame().drop(columns=["actual_high_f", "outcome"])
        assert find_leaked_features(df) == {}

    def test_text_columns_are_skipped(self):
        df = honest_frame()
        assert "market_ticker" not in find_leaked_features(df)


class TestWithhold:
    def test_a_leaked_forecast_takes_the_whole_forecast_family_with_it(self):
        df = honest_frame()
        clean, withheld = withhold_leaked_features(df, {"forecast_high_f": "actual_high_f"})
        assert withheld == ["forecast_high_f", "forecast_low_f", "forecast_vs_strike"]
        assert not any(c.startswith("forecast_") for c in clean.columns)

    def test_labels_and_other_features_are_kept(self):
        df = honest_frame()
        clean, _ = withhold_leaked_features(df, {"forecast_high_f": "actual_high_f"})
        for col in ("outcome", "actual_high_f", "yes_mid", "strike_temp_f"):
            assert col in clean.columns
        assert len(clean) == len(df)

    def test_a_non_forecast_leak_drops_only_that_column(self):
        df = honest_frame()
        clean, withheld = withhold_leaked_features(df, {"implied_prob": "outcome"})
        assert withheld == ["implied_prob"]
        assert "forecast_high_f" in clean.columns

    def test_nothing_leaked_means_nothing_dropped(self):
        df = honest_frame()
        clean, withheld = withhold_leaked_features(df, {})
        assert withheld == []
        assert list(clean.columns) == list(df.columns)


class TestSummarize:
    def test_counts_markets_and_events(self):
        s = summarize(honest_frame())
        assert (s.rows, s.markets, s.events) == (20, 4, 5)
        assert 0.0 <= s.yes_rate <= 1.0


class TestBundledSample:
    """Facts about the bundled sample that the README states."""

    def test_legacy_columns_are_renamed_to_the_strategy_contract(self):
        df = load_prebuilt_dataset(SAMPLE_DATASET)
        assert "climatology_std_f" in df.columns
        assert "climatology_high_f" in df.columns
        assert "climo_high_f_std" not in df.columns

    def test_sample_is_one_event_with_five_markets(self):
        s = summarize(load_prebuilt_dataset(SAMPLE_DATASET))
        assert (s.rows, s.markets, s.events) == (185, 5, 1)

    def test_sample_forecast_is_leaked_and_gets_withheld(self):
        clean, s = prepare_for_evaluation(load_prebuilt_dataset(SAMPLE_DATASET))
        assert s.leaked == {"forecast_high_f": "actual_high_f"}
        assert "forecast_high_f" in s.withheld
        assert not any(c.startswith("forecast_") for c in clean.columns)
        assert "outcome" in clean.columns
