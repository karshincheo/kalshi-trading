"""Tests for the research loop, run end to end with a stub LLM client.

No network and no API key. The stub stands in for the Anthropic client and
returns canned strategy code. Everything else is real: the static check, the
subprocess runner, the simulator and the git history.
"""

from datetime import date, timedelta
from types import SimpleNamespace

import anthropic
import httpx
import pandas as pd
import pytest

from app.autoresearch.config import AutoresearchSettings
from app.autoresearch.evaluate import Evaluator
from app.autoresearch.git_manager import GitManager
from app.autoresearch.loop import LLMCallError, Orchestrator
from app.autoresearch.prepare import DataPipeline
from app.autoresearch.scoring import market_implied_brier

# The market says 40 cents on every row and half the rows resolve YES, so the
# market's Brier is (0.36 + 0.16) / 2 = 0.26. YES happens when volume is high.
MARKET_MID = 0.40


def make_dataset(days: int = 10, leak: bool = False) -> pd.DataFrame:
    rows = []
    start = date(2026, 3, 1)
    for d in range(days):
        for m in range(4):
            yes = m % 2 == 0
            rows.append({
                "timestamp": pd.Timestamp(start + timedelta(days=d)),
                "market_ticker": f"D{d}-M{m}",
                "city": "BOS",
                "target_date": start + timedelta(days=d),
                "strike_temp_f": 50.0 + m,
                "yes_bid": MARKET_MID - 0.01,
                "yes_ask": MARKET_MID + 0.01,
                "yes_mid": MARKET_MID,
                "volume_24h": 500 if yes else 10,
                "implied_prob": MARKET_MID,
                "forecast_high_f": 60.0 + d + m,
                "actual_high_f": 60.0 + d + m + (0.0 if leak else 1.5 - m),
                "outcome": 1.0 if yes else 0.0,
            })
    return pd.DataFrame(rows)


def strategy(body: str, hypothesis: str = "test candidate") -> str:
    return f"# {hypothesis}\ndef predict(row):\n{body}\n"


# Reads the one honest signal in the synthetic data. Brier 0.01.
GOOD = strategy(
    "    yes = row['volume_24h'] > 100\n"
    "    return {'action': 'BUY_YES' if yes else 'BUY_NO', 'fair_value': 0.9 if yes else 0.1}",
    "volume predicts the outcome",
)
# Trades, but is confidently wrong. Brier 0.81.
BAD = strategy(
    "    yes = row['volume_24h'] > 100\n"
    "    return {'action': 'BUY_NO' if yes else 'BUY_YES', 'fair_value': 0.1 if yes else 0.9}",
    "volume predicts the opposite",
)
# Better than the market (Brier 0.09 against 0.26) but worse than GOOD.
DECENT = strategy(
    "    yes = row['volume_24h'] > 100\n"
    "    return {'action': 'BUY_YES' if yes else 'BUY_NO', 'fair_value': 0.7 if yes else 0.3}",
    "volume predicts the outcome, shyly",
)
# Echoes the market and never trades.
ECHO = strategy("    return {'action': 'PASS', 'fair_value': row['yes_mid']}", "echo the market")
# Trades only if it can see the forecast.
NEEDS_FORECAST = strategy(
    "    seen = row.get('forecast_high_f') is not None\n"
    "    return {'action': 'BUY_YES' if seen else 'PASS', 'fair_value': 0.9 if seen else 0.4}",
    "use the forecast",
)


def reply(code: str) -> str:
    return f"Here is the strategy.\n```python\n{code}```\n"


class StubClient:
    """Stands in for anthropic.Anthropic. Plays back a script of replies.

    Each script item is a string (returned as the response text) or an
    exception (raised). The last item repeats once the script runs out.
    """

    def __init__(self, script):
        self.script = list(script)
        self.prompts = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, *, model, max_tokens, temperature, messages):
        self.prompts.append(messages[0]["content"])
        item = self.script[min(len(self.prompts) - 1, len(self.script) - 1)]
        if isinstance(item, BaseException):
            raise item
        return SimpleNamespace(content=[SimpleNamespace(text=item)])


class StubPipeline:
    """A DataPipeline that serves a fixed frame. The split is the real one."""

    split = DataPipeline.split

    def __init__(self, config, df):
        self.config = config
        self.df = df
        self.closed = False

    def build_dataset(self, start_date=None, end_date=None):
        return self.df.copy()

    def close(self):
        self.closed = True


def api_error() -> anthropic.APIConnectionError:
    return anthropic.APIConnectionError(
        message="connection refused", request=httpx.Request("POST", "https://llm.invalid")
    )


@pytest.fixture()
def run_loop(tmp_path):
    def _run(script, df=None, resume_code=ECHO, max_iterations=5, **overrides):
        settings = {
            "anthropic_api_key": "not-a-real-key",
            "anthropic_model": "stub-model",
            "data_dir": tmp_path / "data",
            "kalshi_fee_rate": 0.0,
            "slippage_bps": 0.0,
            "plateau_patience": 3,
            "sandbox_max_retries": 1,
            "llm_max_consecutive_failures": 2,
        }
        settings.update(overrides)
        config = AutoresearchSettings(**settings)
        client = StubClient(script)
        pipeline = StubPipeline(config, make_dataset() if df is None else df)
        git = GitManager(config.iterations_dir)
        loop = Orchestrator(config, pipeline, Evaluator(config), git, client=client)
        result = loop.run(max_iterations=max_iterations, resume_code=resume_code)
        return result, client, git, pipeline

    return _run


def validation_market_brier() -> float:
    config = AutoresearchSettings()
    _, val, _ = StubPipeline(config, make_dataset()).split(make_dataset())
    return market_implied_brier(val)


class TestTheBar:
    def test_bar_is_the_market_when_the_start_only_echoes_it(self, run_loop):
        result, *_ = run_loop([reply(BAD)], max_iterations=1)
        assert result.market_brier == pytest.approx(validation_market_brier())
        assert result.market_brier == pytest.approx(0.26)
        assert result.seed_brier == pytest.approx(result.market_brier)
        assert result.bar_brier == pytest.approx(result.market_brier)

    def test_bar_is_the_starting_strategy_when_it_is_better_than_the_market(self, run_loop):
        result, *_ = run_loop([reply(DECENT)], resume_code=GOOD, max_iterations=1)
        assert result.seed_brier == pytest.approx(0.01)
        assert result.bar_brier == pytest.approx(0.01)

    def test_bar_is_the_market_when_the_starting_strategy_is_worse(self, run_loop):
        result, *_ = run_loop([reply(BAD)], resume_code=BAD, max_iterations=1)
        assert result.seed_brier == pytest.approx(0.81)
        assert result.bar_brier == pytest.approx(0.26)


class TestAcceptReject:
    def test_first_candidate_is_rejected_when_it_is_worse(self, run_loop):
        """Regression: the best score started at infinity, so the first
        candidate was always accepted, however bad."""
        result, _, git, _ = run_loop([reply(BAD)], max_iterations=1)
        assert not result.improved
        assert result.best_iteration == 0
        assert result.best_code == ECHO
        assert result.best_brier == pytest.approx(result.bar_brier)
        assert git.get_best_iteration() is None  # nothing was tagged as accepted

    def test_a_better_candidate_is_accepted(self, run_loop):
        result, _, git, _ = run_loop([reply(GOOD)], max_iterations=1, target_brier_skill=0.99)
        assert result.improved
        assert result.best_iteration == 1
        assert result.best_code == GOOD.strip()
        assert result.best_brier == pytest.approx(0.01)
        assert git.get_best_iteration()["brier"] == pytest.approx(0.01)

    def test_a_candidate_between_the_market_and_the_start_is_rejected(self, run_loop):
        """Beating the market is not enough if the run started from something better."""
        result, *_ = run_loop([reply(DECENT)], resume_code=GOOD, max_iterations=1)
        assert not result.improved
        assert result.best_code == GOOD

    def test_a_candidate_that_never_trades_is_rejected(self, run_loop):
        result, *_ = run_loop([reply(ECHO)], resume_code=BAD, max_iterations=1)
        assert not result.improved

    def test_each_accepted_candidate_raises_the_bar(self, run_loop):
        result, client, _, _ = run_loop(
            [reply(DECENT), reply(BAD), reply(GOOD), reply(DECENT)],
            max_iterations=4, target_brier_skill=0.99,
        )
        assert result.best_iteration == 3
        assert result.best_brier == pytest.approx(0.01)
        # The prompt always shows the current score to beat.
        assert "Score to beat: 0.2600" in client.prompts[0]
        assert "Score to beat: 0.0900" in client.prompts[1]
        assert "Score to beat: 0.0100" in client.prompts[3]

    def test_every_evaluated_candidate_is_committed_to_the_history(self, run_loop):
        _, _, git, _ = run_loop([reply(BAD), reply(GOOD)], max_iterations=2, target_brier_skill=0.99)
        log = git._run(["git", "log", "--format=%s"]).splitlines()
        assert log[0].startswith("iter 2 [ACCEPTED]: brier=0.0100")
        assert log[1].startswith("iter 1 [rejected]: brier=0.8100")


class TestStopConditions:
    def test_stops_at_the_target_relative_to_the_market(self, run_loop):
        result, client, _, _ = run_loop([reply(GOOD)], max_iterations=5, target_brier_skill=0.10)
        assert result.total_iterations == 1
        assert result.stop_reason.startswith("Target reached")
        assert len(client.prompts) == 1

    def test_does_not_stop_at_once_just_because_the_market_is_already_good(self, run_loop):
        """Regression: the old fixed target (0.15) was worse than the market's
        own score on the sample (0.083), so a run would stop immediately."""
        result, *_ = run_loop([reply(BAD)], max_iterations=2, plateau_patience=10)
        assert result.total_iterations == 2
        assert result.stop_reason == "Max iterations reached."

    def test_repeated_worse_candidates_end_in_a_plateau(self, run_loop):
        result, *_ = run_loop([reply(BAD)], max_iterations=10, plateau_patience=3)
        assert result.total_iterations == 3
        assert result.stop_reason.startswith("Plateau")
        assert not result.failed
        assert result.failed_iterations == 0


class TestLlmFailures:
    def test_api_errors_are_reported_as_a_failure_not_a_plateau(self, run_loop):
        result, client, _, _ = run_loop(
            [api_error()], max_iterations=10, plateau_patience=1, llm_max_consecutive_failures=2,
        )
        assert result.failed
        assert result.stop_reason.startswith("LLM failure")
        assert "APIConnectionError" in result.stop_reason
        assert "Plateau" not in result.stop_reason
        assert result.failed_iterations == 2
        assert result.total_iterations == 2
        assert not result.improved

    def test_replies_with_no_code_are_also_a_failure(self, run_loop):
        result, *_ = run_loop(["I could not think of anything."], max_iterations=10, plateau_patience=1)
        assert result.failed
        assert "No ```python code block" in result.stop_reason

    def test_code_that_fails_the_static_check_is_never_run(self, run_loop, tmp_path):
        marker = tmp_path / "ran.txt"
        hostile = strategy(f"    open({str(marker)!r}, 'w')\n    return {{}}")
        result, *_ = run_loop([reply(hostile)], max_iterations=10)
        assert result.failed
        assert "Blocked call: open()" in result.stop_reason
        assert not marker.exists()

    def test_a_single_failure_does_not_stop_the_run_or_count_as_a_plateau(self, run_loop):
        result, *_ = run_loop(
            [api_error(), reply(GOOD)], max_iterations=2, plateau_patience=1, target_brier_skill=0.99,
        )
        assert not result.failed
        assert result.failed_iterations == 1
        assert result.improved and result.best_iteration == 2

    def test_api_errors_are_retried_within_an_iteration(self, run_loop):
        result, client, _, _ = run_loop(
            [api_error(), reply(GOOD)], max_iterations=1, sandbox_max_retries=2, target_brier_skill=0.99,
        )
        assert result.improved and result.failed_iterations == 0
        assert len(client.prompts) == 2
        assert "RETRY" not in client.prompts[1]  # nothing to tell the model about

    def test_bad_code_is_retried_with_the_error_in_the_prompt(self, run_loop):
        bad_import = "import os\n" + GOOD
        result, client, _, _ = run_loop(
            [reply(bad_import), reply(GOOD)], max_iterations=1, sandbox_max_retries=2, target_brier_skill=0.99,
        )
        assert result.improved
        assert "Blocked import: os" in client.prompts[1]

    def test_call_llm_wraps_sdk_errors(self, run_loop):
        config = AutoresearchSettings(anthropic_model="stub-model")
        loop = Orchestrator(config, None, None, None, client=StubClient([api_error()]))
        with pytest.raises(LLMCallError, match="APIConnectionError"):
            loop._call_llm("prompt")

    def test_a_bug_is_not_swallowed(self, run_loop):
        """Only the SDK's errors count as an LLM failure. Anything else surfaces."""
        with pytest.raises(ZeroDivisionError):
            run_loop([ZeroDivisionError("bug in the client code")], max_iterations=1)


class TestLeakHandling:
    def test_leaked_features_are_withheld_from_candidates(self, run_loop):
        df = make_dataset(leak=True)
        assert (df["forecast_high_f"] == df["actual_high_f"]).all()
        result, *_ = run_loop([reply(NEEDS_FORECAST)], df=df, max_iterations=1)
        assert result.withheld_features == ("forecast_high_f",)
        # The candidate trades only when it can see the forecast. It could not.
        assert not result.improved

    def test_an_honest_forecast_is_passed_through(self, run_loop):
        result, _, git, _ = run_loop([reply(NEEDS_FORECAST)], max_iterations=1)
        assert result.withheld_features == ()
        assert "brier=" in git._run(["git", "log", "-1", "--format=%s"])


class TestHousekeeping:
    def test_no_data_is_a_failure(self, run_loop):
        result, *_ = run_loop([reply(GOOD)], df=pd.DataFrame())
        assert result.failed and result.stop_reason == "No data available."

    def test_too_few_dates_to_split_is_a_failure(self, run_loop):
        result, client, _, _ = run_loop([reply(GOOD)], df=make_dataset(days=2))
        assert result.failed and "validation split" in result.stop_reason
        assert client.prompts == []

    def test_pipeline_is_closed(self, run_loop):
        *_, pipeline = run_loop([reply(BAD)], max_iterations=1)
        assert pipeline.closed

    def test_the_shipped_seed_and_prompt_template_work_together(self, run_loop):
        result, client, _, _ = run_loop([reply(BAD)], resume_code=None, max_iterations=1)
        assert "Forecast-vs-strike" in client.prompts[0]
        assert "Score to beat: 0.2600" in client.prompts[0]
        assert "{best_brier}" not in client.prompts[0]
        assert "Sharpe" not in client.prompts[0]
        assert result.seed_brier is not None
