"""Tests for the offline demo and the baseline strategy it ships.

These pin behavior, not performance. No test asserts that a strategy makes
money: on a one-event sample that would be pinning noise.
"""

import importlib
import re
from pathlib import Path

import pytest

from app.autoresearch import demo
from app.autoresearch.dataset import load_prebuilt_dataset, prepare_for_evaluation
from app.autoresearch.sandbox import validate_strategy_source


@pytest.fixture()
def baseline():
    """A fresh copy of the baseline module (it keeps per-run state)."""
    from app.autoresearch.strategies import fade_longshot

    return importlib.reload(fade_longshot)


def row(mid, ticker="MKT-A") -> dict:
    return {"yes_mid": mid, "market_ticker": ticker}


class TestFadeLongshotBaseline:
    def test_passes_the_static_safety_check(self):
        assert validate_strategy_source(demo.BASELINE_STRATEGY.read_text()) == []

    def test_fades_a_longshot(self, baseline):
        out = baseline.predict(row(0.08))
        assert out["action"] == "BUY_NO"
        assert out["fair_value"] == pytest.approx(0.04)

    def test_backs_a_favourite(self, baseline):
        out = baseline.predict(row(0.92))
        assert out["action"] == "BUY_YES"
        assert out["fair_value"] == pytest.approx(0.96)

    @pytest.mark.parametrize("mid", [0.11, 0.30, 0.50, 0.89])
    def test_echoes_the_market_in_the_middle(self, baseline, mid):
        out = baseline.predict(row(mid))
        assert out["action"] == "PASS"
        assert out["fair_value"] == mid

    def test_passes_when_the_edge_is_too_small(self, baseline):
        out = baseline.predict(row(0.02))  # half of 2 cents is a 1 cent edge
        assert out["action"] == "PASS"

    def test_enters_each_market_once(self, baseline):
        assert baseline.predict(row(0.08, "A"))["action"] == "BUY_NO"
        assert baseline.predict(row(0.07, "A"))["action"] == "PASS"
        assert baseline.predict(row(0.08, "B"))["action"] == "BUY_NO"

    @pytest.mark.parametrize("mid", [None, 0.0, 1.0, -0.1])
    def test_bad_prices_never_raise(self, baseline, mid):
        out = baseline.predict(row(mid))
        assert out["action"] == "PASS"
        assert 0.0 <= out["fair_value"] <= 1.0

    def test_fair_value_is_always_a_probability(self, baseline):
        for i in range(1, 100):
            out = baseline.predict(row(i / 100, ticker=f"M{i}"))
            assert 0.0 < out["fair_value"] < 1.0


class TestSafetyGate:
    def test_every_unsafe_example_is_rejected(self):
        results = [g for g in demo.run_safety_gate() if not g.expected_safe]
        assert len(results) == len(demo.UNSAFE_EXAMPLES)
        assert all(not g.accepted for g in results)

    def test_shipped_strategies_are_accepted(self):
        results = [g for g in demo.run_safety_gate() if g.expected_safe]
        assert [g.name for g in results] == ["seed_strategy.py", "fade_longshot.py"]
        assert all(g.accepted for g in results)

    def test_runaway_example_passes_the_static_check(self):
        # That is the point of it: only the subprocess timeout stops it.
        assert validate_strategy_source(demo.RUNAWAY_STRATEGY) == []


@pytest.fixture(scope="module")
def backtest(tmp_path_factory):
    df, _ = prepare_for_evaluation(load_prebuilt_dataset(demo.SAMPLE_DATASET))
    sandbox = str(tmp_path_factory.mktemp("sandbox"))
    market_brier, rows, _ = demo.run_backtests(df, sandbox)
    return market_brier, {r.name: r for r in rows}


class TestDemoEndToEnd:

    def test_strategies_evaluate_without_errors(self, backtest):
        _, rows = backtest
        assert all(r.error == "" for r in rows.values())

    def test_seed_does_not_trade_and_echoes_the_market(self, backtest):
        market_brier, rows = backtest
        seed = rows["seed_strategy"]
        assert seed.signals == 0 and seed.positions == 0
        assert seed.brier == pytest.approx(market_brier)
        assert seed.net_pnl == 0.0

    def test_baseline_really_trades(self, backtest):
        _, rows = backtest
        base = rows["fade_longshot"]
        assert base.signals >= 1
        assert base.fills >= 1
        assert 1 <= base.positions <= base.fills <= base.signals

    def test_market_brier_matches_a_direct_calculation(self, backtest):
        market_brier, _ = backtest
        df = load_prebuilt_dataset(demo.SAMPLE_DATASET)
        expected = ((df["implied_prob"] - df["outcome"]) ** 2).mean()
        assert market_brier == pytest.approx(expected)

    def test_demo_exits_zero_and_prints_every_section(self, capsys):
        assert demo.run_demo() == 0
        out = capsys.readouterr().out
        for needle in (
            "[1/3] Safety gate",
            "[2/3] Data checks",
            "[3/3] Backtest",
            "REJECT  reads a local file",
            "REJECT  reads the labels via pandas",
            "REJECT  writes a file via numpy",
            "ACCEPT  seed_strategy.py",
            "LEAK: forecast_high_f equals actual_high_f",
            "market price",
            "fade_longshot",
            "Sample size: 1 event. Markets",
        ):
            assert needle in out
        assert "DEMO FAILED" not in out

    def test_demo_fails_loudly_if_the_gate_lets_unsafe_code_through(self, monkeypatch, capsys):
        monkeypatch.setattr(demo, "validate_strategy_source", lambda code: [])
        assert demo.run_demo() == 1
        assert "DEMO FAILED" in capsys.readouterr().out


class TestReadmeStaysTrue:
    """The README pastes the demo output. Keep the paste honest."""

    README = Path(__file__).resolve().parents[4] / "README.md"

    @staticmethod
    def _normalize(text: str) -> str:
        # The kill time is measured, so it can differ by a tenth of a second.
        text = re.sub(r"killed after \d+\.\d+s", "killed after N.Ns", text)
        return "\n".join(line.rstrip() for line in text.strip().splitlines())

    def test_pasted_demo_output_matches_the_real_output(self, capsys):
        if not self.README.exists():
            pytest.skip("README not present (installed outside the repo)")
        match = re.search(
            r"<!-- demo-output:start -->\n```\n(.*?)\n```\n<!-- demo-output:end -->",
            self.README.read_text(),
            re.DOTALL,
        )
        assert match, "README is missing the demo-output block"
        assert demo.run_demo() == 0
        actual = capsys.readouterr().out
        assert self._normalize(match.group(1)) == self._normalize(actual)
