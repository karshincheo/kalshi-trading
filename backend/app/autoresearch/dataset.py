"""
Prebuilt dataset loading and look-ahead leak checks.

Two jobs, both about keeping an evaluation honest:

1. `load_prebuilt_dataset` reads a parquet file and renames older column
   names to the ones the strategy contract documents (see program.md).
2. `find_leaked_features` flags any feature a strategy can see that is equal
   to a label on every labelled row. A "forecast" that matches the realized
   temperature exactly is not a forecast, it is the answer. Such columns are
   withheld from strategies by `withhold_leaked_features`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from app.autoresearch.prepare import AGENT_COLUMNS, LABEL_COLUMNS

# Older exports used different names for the climatology columns.
LEGACY_COLUMN_ALIASES = {
    "climo_high_f_mean": "climatology_high_f",
    "climo_low_f_mean": "climatology_low_f",
    "climo_high_f_std": "climatology_std_f",
}

# All forecast_* features come from one upstream weather call, so if one of
# them is leaked the whole family is treated as leaked.
FORECAST_PREFIX = "forecast_"


@dataclass
class DatasetSummary:
    """What a dataset can and cannot support, in numbers."""

    rows: int
    markets: int
    events: int
    yes_rate: float | None
    leaked: dict[str, str] = field(default_factory=dict)
    withheld: list[str] = field(default_factory=list)


def load_prebuilt_dataset(path: str | Path) -> pd.DataFrame:
    """Read a prebuilt dataset parquet and normalize it to the agent contract."""
    df = pd.read_parquet(path)
    renames = {
        old: new
        for old, new in LEGACY_COLUMN_ALIASES.items()
        if old in df.columns and new not in df.columns
    }
    df = df.rename(columns=renames)
    if "target_date" in df.columns:
        df["target_date"] = pd.to_datetime(df["target_date"]).dt.date
    return df.reset_index(drop=True)


def find_leaked_features(
    df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    label_columns: list[str] | None = None,
    atol: float = 1e-9,
) -> dict[str, str]:
    """
    Return {feature: label} for every feature that equals a label on every
    row where both are present.

    Exact equality on all rows is a strict test on purpose. It does not catch
    subtle leaks. It does catch the blunt one that matters most here: a
    feature column filled from the same source as the outcome.
    """
    features = feature_columns if feature_columns is not None else AGENT_COLUMNS
    labels = label_columns if label_columns is not None else LABEL_COLUMNS

    leaked: dict[str, str] = {}
    for feature in features:
        if feature not in df.columns or not pd.api.types.is_numeric_dtype(df[feature]):
            continue
        for label in labels:
            if label not in df.columns or not pd.api.types.is_numeric_dtype(df[label]):
                continue
            both = df[[feature, label]].dropna()
            if both.empty:
                continue
            if np.allclose(both[feature].to_numpy(), both[label].to_numpy(), rtol=0.0, atol=atol):
                leaked[feature] = label
                break
    return leaked


def withhold_leaked_features(
    df: pd.DataFrame, leaked: dict[str, str]
) -> tuple[pd.DataFrame, list[str]]:
    """
    Drop leaked features, and the rest of the forecast family if any
    forecast feature leaked. Labels are kept so the result can still be scored.

    Returns (clean_df, withheld_column_names).
    """
    withheld = set(leaked)
    if any(col.startswith(FORECAST_PREFIX) for col in leaked):
        withheld.update(c for c in df.columns if c.startswith(FORECAST_PREFIX))
    ordered = [c for c in df.columns if c in withheld]
    return df.drop(columns=ordered), ordered


def summarize(df: pd.DataFrame) -> DatasetSummary:
    """Count rows, markets and independent events in a dataset."""
    markets = df["market_ticker"].nunique() if "market_ticker" in df.columns else 0
    if "event_ticker" in df.columns:
        events = df["event_ticker"].nunique()
    elif {"city", "target_date"} <= set(df.columns):
        events = len(df[["city", "target_date"]].drop_duplicates())
    else:
        events = 0
    yes_rate = None
    if "outcome" in df.columns and df["outcome"].notna().any():
        yes_rate = float(df["outcome"].dropna().mean())
    return DatasetSummary(rows=len(df), markets=markets, events=events, yes_rate=yes_rate)


def prepare_for_evaluation(df: pd.DataFrame) -> tuple[pd.DataFrame, DatasetSummary]:
    """Run the leak check, withhold what it finds, and summarize the result."""
    summary = summarize(df)
    summary.leaked = find_leaked_features(df)
    clean, summary.withheld = withhold_leaked_features(df, summary.leaked)
    return clean, summary
