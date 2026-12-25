"""
Module D: The Orchestrator.

Manages the LLM-driven research loop:
  1. Load data, withhold leaked features, split by date
  2. Score the starting strategy and the market's own price on validation.
     The better of the two is the bar a candidate has to beat.
  3. Prompt the LLM, extract code, run the static check
  4. Evaluate the candidate on validation
  5. Accept it only if it ran cleanly, traded, and beat the bar
  6. Commit, repeat

Stops when: max iterations, the target relative to the market is reached,
a plateau, repeated LLM failures (reported as a failure), or SIGINT.
"""
from __future__ import annotations

import logging
import re
import signal
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Optional

import anthropic

from app.autoresearch.config import AutoresearchSettings
from app.autoresearch.dataset import prepare_for_evaluation
from app.autoresearch.evaluate import Evaluator
from app.autoresearch.git_manager import GitManager
from app.autoresearch.prepare import DataPipeline
from app.autoresearch.sandbox import validate_strategy_source
from app.autoresearch.scoring import EvaluationResult, market_implied_brier

logger = logging.getLogger(__name__)


class LLMCallError(RuntimeError):
    """The LLM API call itself failed (network, auth, rate limit, ...)."""


@dataclass
class IterationRecord:
    """Summary of one iteration for the history ring buffer."""
    iteration: int
    hypothesis: str
    val_brier: Optional[float]  # None when no candidate was evaluated
    val_sharpe: Optional[float]
    accepted: bool
    error: str = ""


@dataclass
class OrchestratorResult:
    """Final result of the autoresearch loop."""
    run_id: str
    total_iterations: int
    best_brier: float  # best accepted candidate, or the bar if none was accepted
    best_sharpe: Optional[float]
    best_iteration: int  # 0 means no candidate beat the bar
    best_code: str
    stop_reason: str
    seed_brier: Optional[float] = None  # starting strategy on validation
    market_brier: Optional[float] = None  # market price on the same rows
    bar_brier: Optional[float] = None  # what a candidate had to beat
    failed_iterations: int = 0  # iterations with no usable LLM response
    failed: bool = False  # the run stopped because something broke
    withheld_features: tuple[str, ...] = ()

    @property
    def improved(self) -> bool:
        """True if at least one candidate beat the bar."""
        return self.best_iteration > 0


class Orchestrator:
    """Drives the autonomous research loop."""

    def __init__(
        self,
        config: AutoresearchSettings,
        pipeline: DataPipeline,
        evaluator: Evaluator,
        git_manager: GitManager,
        client: Any = None,
    ) -> None:
        """
        `client` is anything with the Anthropic SDK's `messages.create`
        method. Tests pass a stub, so the loop can run with no network and
        no API key. When it is None a real client is built from the config.
        """
        self.config = config
        self.pipeline = pipeline
        self.evaluator = evaluator
        self.git = git_manager
        self._client = client or anthropic.Anthropic(api_key=config.anthropic_api_key)
        self._stop_requested = False
        self._prompt_template = self._load_prompt_template()

    def run(
        self,
        max_iterations: Optional[int] = None,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
        resume_code: Optional[str] = None,
    ) -> OrchestratorResult:
        """
        Execute the full autoresearch loop.

        Args:
            max_iterations: Override config max_iterations.
            start_date: Data start date.
            end_date: Data end date.
            resume_code: Strategy code to resume from (instead of seed).

        Returns:
            OrchestratorResult with the best strategy found.
        """
        max_iter = max_iterations or self.config.max_iterations
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]

        # Register SIGINT handler
        original_handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, self._handle_sigint)

        try:
            return self._run_loop(run_id, max_iter, start_date, end_date, resume_code)
        finally:
            signal.signal(signal.SIGINT, original_handler)
            self.pipeline.close()

    def _run_loop(
        self,
        run_id: str,
        max_iter: int,
        start_date: Optional[date],
        end_date: Optional[date],
        resume_code: Optional[str],
    ) -> OrchestratorResult:
        # Step 1: Load data, withhold leaked features, split
        logger.info("Building dataset...")
        df = self.pipeline.build_dataset(start_date, end_date)
        if df.empty:
            return OrchestratorResult(
                run_id=run_id, total_iterations=0,
                best_brier=1.0, best_sharpe=None,
                best_iteration=0, best_code="",
                stop_reason="No data available.", failed=True,
            )

        # Same rule as `evaluate` and `demo`: a feature that equals a label
        # never reaches a strategy. Checked on the full frame, before the
        # split, so every split sees the same columns.
        df, summary = prepare_for_evaluation(df)
        withheld = tuple(summary.withheld)
        if summary.leaked:
            logger.warning(
                "LOOK-AHEAD LEAK: %s. Withheld from strategies for this run: %s",
                ", ".join(f"{f} equals {lab} on every row" for f, lab in summary.leaked.items()),
                ", ".join(withheld),
            )

        train, val, holdout = self.pipeline.split(df)
        logger.info("Data splits: train=%d, val=%d, holdout=%d", len(train), len(val), len(holdout))

        if val.empty:
            return OrchestratorResult(
                run_id=run_id, total_iterations=0,
                best_brier=1.0, best_sharpe=None,
                best_iteration=0, best_code="",
                stop_reason="Insufficient data for validation split.", failed=True,
                withheld_features=withheld,
            )

        # Step 2: Initialize git
        self.git.init_repo()
        self.git.create_branch(run_id)

        # Step 3: Load starting strategy
        if resume_code:
            current_code = resume_code
        else:
            seed_path = Path(__file__).parent / "strategies" / "seed_strategy.py"
            current_code = seed_path.read_text()

        # Step 4: Set the bar. A candidate must beat both the strategy the
        # run started from and the market's own price on the same rows.
        train_result = self.evaluator.evaluate(current_code, train, label="train")
        val_result = self.evaluator.evaluate(current_code, val, label="val")
        seed_brier = val_result.brier_score
        market_brier = market_implied_brier(val)
        bar_brier = seed_brier if market_brier is None else min(seed_brier, market_brier)
        target_brier = (
            market_brier * (1.0 - self.config.target_brier_skill)
            if market_brier else None
        )
        logger.info(
            "Bar to beat on validation: %.4f (starting strategy %.4f, market price %s). "
            "Early-stop target: %s",
            bar_brier, seed_brier,
            f"{market_brier:.4f}" if market_brier is not None else "N/A",
            f"{target_brier:.4f}" if target_brier is not None else "none",
        )

        best_brier = bar_brier
        best_sharpe = None
        best_code = current_code
        best_iteration = 0
        plateau_counter = 0
        failed_iterations = 0
        consecutive_failures = 0
        history: deque[IterationRecord] = deque(maxlen=10)

        def finish(iterations: int, reason: str, failed: bool = False) -> OrchestratorResult:
            logger.info(
                "Run %s complete: %d iterations, best_brier=%.4f, reason=%s",
                run_id, iterations, best_brier, reason,
            )
            return OrchestratorResult(
                run_id=run_id,
                total_iterations=iterations,
                best_brier=best_brier,
                best_sharpe=best_sharpe,
                best_iteration=best_iteration,
                best_code=best_code,
                stop_reason=reason,
                seed_brier=seed_brier,
                market_brier=market_brier,
                bar_brier=bar_brier,
                failed_iterations=failed_iterations,
                failed=failed,
                withheld_features=withheld,
            )

        logger.info("Starting autoresearch loop: run_id=%s, max_iter=%d", run_id, max_iter)

        for iteration in range(1, max_iter + 1):
            if self._stop_requested:
                return finish(iteration - 1, "User interrupted (SIGINT).")

            t0 = time.monotonic()
            logger.info("=== Iteration %d/%d ===", iteration, max_iter)

            prompt = self._build_prompt(
                current_code, train_result, val_result, history, best_brier,
            )

            new_code, llm_error = self._call_llm_with_retries(prompt, iteration)
            if new_code is None:
                # No candidate exists, so there is nothing to score. This is
                # a failure of the pipeline, not evidence of a plateau.
                failed_iterations += 1
                consecutive_failures += 1
                history.append(IterationRecord(
                    iteration=iteration, hypothesis="(no candidate produced)",
                    val_brier=None, val_sharpe=None,
                    accepted=False, error=llm_error,
                ))
                if consecutive_failures >= self.config.llm_max_consecutive_failures:
                    return finish(
                        iteration,
                        f"LLM failure: {consecutive_failures} iterations in a row "
                        f"produced no usable strategy. Last error: {llm_error}",
                        failed=True,
                    )
                continue
            consecutive_failures = 0

            # Evaluate new strategy on validation
            new_val_result = self.evaluator.evaluate(new_code, val, label="val-new")
            hypothesis = self._extract_hypothesis(new_code)

            # Accept only a clean run that traded and beat the bar.
            accepted = (
                new_val_result.passed
                and new_val_result.brier_score < best_brier
            )

            if accepted:
                best_brier = new_val_result.brier_score
                best_sharpe = new_val_result.sharpe_ratio
                best_code = new_code
                best_iteration = iteration
                current_code = new_code
                plateau_counter = 0
                # The prompt shows metrics for the current strategy.
                train_result = self.evaluator.evaluate(current_code, train, label="train")
                val_result = new_val_result
                logger.info("ACCEPTED iter %d: brier=%.4f", iteration, best_brier)
            else:
                plateau_counter += 1
                logger.info(
                    "rejected iter %d: brier=%.4f (to beat: %.4f)%s",
                    iteration, new_val_result.brier_score, best_brier,
                    "" if new_val_result.passed else " [did not pass: error, timeout or no trades]",
                )

            # Commit to git
            self.git.commit_iteration(
                iteration=iteration,
                strategy_code=new_code,
                val_brier=new_val_result.brier_score,
                hypothesis=hypothesis,
                accepted=accepted,
            )

            history.append(IterationRecord(
                iteration=iteration,
                hypothesis=hypothesis,
                val_brier=new_val_result.brier_score,
                val_sharpe=new_val_result.sharpe_ratio,
                accepted=accepted,
                error=new_val_result.error_log[:200] if new_val_result.error_log else "",
            ))

            elapsed = time.monotonic() - t0
            logger.info("Iteration %d completed in %.1fs", iteration, elapsed)

            # Check stop conditions
            if best_iteration and target_brier is not None and best_brier <= target_brier:
                return finish(
                    iteration,
                    f"Target reached: Brier {best_brier:.4f} is at least "
                    f"{self.config.target_brier_skill:.0%} below the market's {market_brier:.4f}.",
                )

            if plateau_counter >= self.config.plateau_patience:
                return finish(
                    iteration,
                    f"Plateau: {plateau_counter} candidates in a row did not beat the bar.",
                )

        return finish(max_iter, "Max iterations reached.")

    # ------------------------------------------------------------------
    # LLM interaction
    # ------------------------------------------------------------------

    def _call_llm_with_retries(self, prompt: str, iteration: int) -> tuple[Optional[str], str]:
        """
        Call the LLM, extract code, run the static check. Retry on errors.

        Returns (code, "") on success and (None, last_error) when every
        attempt failed.
        """
        last_error = ""

        for attempt in range(1, self.config.sandbox_max_retries + 1):
            # If retrying after bad output, show the model what was wrong.
            retry_prompt = prompt
            if last_error and not last_error.startswith("LLM call failed"):
                retry_prompt += (
                    f"\n\n## RETRY (attempt {attempt}/{self.config.sandbox_max_retries})\n"
                    f"Your previous code had this error:\n```\n{last_error}\n```\n"
                    f"Please fix the issue and return the complete strategy.py."
                )

            try:
                response = self._call_llm(retry_prompt)
            except LLMCallError as e:
                last_error = f"LLM call failed: {e}"
                logger.error("Iter %d attempt %d: %s", iteration, attempt, last_error)
                continue

            if not response:
                last_error = "LLM returned empty response"
                continue

            code = self._extract_code(response)
            if not code:
                last_error = "No ```python code block found in response"
                continue

            errors = validate_strategy_source(code)
            if errors:
                last_error = "; ".join(errors)
                logger.warning("Iter %d attempt %d validation: %s", iteration, attempt, last_error)
                continue

            return code, ""

        logger.error("Iter %d: all %d attempts failed. Last error: %s", iteration, self.config.sandbox_max_retries, last_error)
        return None, last_error

    def _call_llm(self, prompt: str) -> Optional[str]:
        """
        Call the Anthropic API and return the response text.

        Raises LLMCallError when the API call fails. Only the SDK's own
        error type is caught. Anything else is a bug and is left to surface.
        """
        try:
            response = self._client.messages.create(
                model=self.config.anthropic_model,
                max_tokens=self.config.llm_max_tokens,
                temperature=self.config.llm_temperature,
                messages=[{"role": "user", "content": prompt}],
            )
        except anthropic.AnthropicError as e:
            raise LLMCallError(f"{type(e).__name__}: {e}") from e
        return response.content[0].text if response.content else None

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    def _build_prompt(
        self,
        current_code: str,
        train_result: EvaluationResult,
        val_result: EvaluationResult,
        history: deque,
        best_brier: float,
    ) -> str:
        """Fill in the prompt template with current metrics."""
        history_text = ""
        if history:
            lines = []
            for rec in history:
                status = "ACCEPTED" if rec.accepted else "rejected"
                if rec.val_brier is None:
                    lines.append(f"  iter {rec.iteration} [no candidate]: {rec.hypothesis[:80]}")
                else:
                    lines.append(
                        f"  iter {rec.iteration} [{status}]: brier={rec.val_brier:.4f} "
                        f"- {rec.hypothesis[:80]}"
                    )
                if rec.error:
                    lines.append(f"    error: {rec.error[:100]}")
            history_text = "\n".join(lines)
        else:
            history_text = "  (first iteration, no history yet)"

        def _fmt(v, fmt=".4f"):
            return f"{v:{fmt}}" if v is not None else "N/A"

        return self._prompt_template.format(
            best_brier=_fmt(best_brier),
            iteration_history=history_text,
            current_strategy_code=current_code,
            train_brier=_fmt(train_result.brier_score),
            val_brier=_fmt(val_result.brier_score),
            train_trades=str(train_result.num_trades),
            val_trades=str(val_result.num_trades),
            train_winrate=_fmt(train_result.win_rate, ".1%"),
            val_winrate=_fmt(val_result.win_rate, ".1%"),
            execution_log=val_result.error_log[:500] if val_result.error_log else "(clean run)",
        )

    def _load_prompt_template(self) -> str:
        """Load program.md prompt template."""
        prompt_path = Path(__file__).parent / "program.md"
        return prompt_path.read_text()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_code(response: str) -> Optional[str]:
        """Extract Python code from ```python ... ``` markers."""
        pattern = r"```python\s*\n(.*?)```"
        matches = re.findall(pattern, response, re.DOTALL)
        if not matches:
            # Try without language specifier
            pattern = r"```\s*\n(.*?)```"
            matches = re.findall(pattern, response, re.DOTALL)
        if matches:
            # Return the longest match (most likely the full strategy)
            return max(matches, key=len).strip()
        return None

    @staticmethod
    def _extract_hypothesis(code: str) -> str:
        """Extract the hypothesis comment from the top of strategy code."""
        lines = code.split("\n")
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("#") and len(stripped) > 5:
                # Skip shebang and encoding lines
                if stripped.startswith("#!") or "coding" in stripped:
                    continue
                return stripped.lstrip("# ").strip()
            if stripped.startswith('"""') or stripped.startswith("'''"):
                # First line of docstring
                content = stripped.strip('"').strip("'").strip()
                if content:
                    return content
                # Multi-line docstring: get second line
                if len(lines) > lines.index(line) + 1:
                    return lines[lines.index(line) + 1].strip().strip('"').strip("'").strip()
        return "(no hypothesis stated)"

    def _handle_sigint(self, signum, frame):
        logger.info("SIGINT received. Stopping after the current iteration.")
        self._stop_requested = True
