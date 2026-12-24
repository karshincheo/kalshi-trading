"""
Baseline Strategy: fade the favourite-longshot bias.

Hypothesis: in betting and prediction markets, cheap contracts tend to win
less often than their price implies and expensive contracts tend to win more
often (the favourite-longshot bias). So shade the market price away from 0.5
in both tails and trade the difference.

This is a deliberately simple reference point for the evaluation harness, not
a tuned strategy. It uses market prices only (no weather features), and its
two numbers were fixed before it was ever run on the bundled sample:

  TAIL   = 0.10  a contract is a "longshot" at or below 10 cents and a
                 "favourite" at or above 90 cents
  SHRINK = 0.5   assume the cheap side of a tail contract is worth half its price

It enters each market at most once, on the first snapshot that qualifies.
"""

TAIL = 0.10
SHRINK = 0.5
MIN_EDGE = 0.02

_entered = set()


def predict(row: dict) -> dict:
    mid = row.get("yes_mid")
    ticker = row.get("market_ticker")

    if mid is None or not (0.0 < mid < 1.0):
        return {"action": "PASS", "fair_value": 0.5, "confidence": 0.0, "limit_price": None}

    if mid <= TAIL:
        fair_value = mid * SHRINK
        action = "BUY_NO"
    elif mid >= 1.0 - TAIL:
        fair_value = 1.0 - (1.0 - mid) * SHRINK
        action = "BUY_YES"
    else:
        return {"action": "PASS", "fair_value": mid, "confidence": 0.0, "limit_price": None}

    edge = abs(fair_value - mid)
    if edge < MIN_EDGE or ticker in _entered:
        return {"action": "PASS", "fair_value": fair_value, "confidence": 0.3, "limit_price": None}

    _entered.add(ticker)
    return {
        "action": action,
        "fair_value": fair_value,
        "confidence": min(0.8, edge * 10),
        "limit_price": None,
    }
