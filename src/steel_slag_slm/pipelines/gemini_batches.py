"""Send many Gemini jobs at once, pause on error bursts, and retry failed jobs in later rounds.

A job is one awaitable call that returns its outcome name ("written", "failed", ...). Jobs
that fail are tried again after the pass over all jobs, waiting longer before each round,
so a short outage or quota burst costs nothing.
"""

import asyncio
import logging
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import TypeVar

from steel_slag_slm.agents.runner import gather_bounded

logger = logging.getLogger(__name__)
JobT = TypeVar("JobT")

RETRY_ROUNDS = 3
RETRY_WAIT_S = 120  # before the first retry round; doubles each round
# This many jobs failing in a row pauses every call for PAUSE_S, then calls resume
PAUSE_AFTER_FAILURES = 8
PAUSE_S = 120
# Pausing this many times without one success means Gemini is unusable (access revoked,
# credit spent): the run stops, and a rerun continues once that is fixed
MAX_PAUSES_IN_A_ROW = 5


@dataclass
class BatchState:
    """A run's outcomes and spending, and whether to pause or stop sending jobs."""

    max_run_usd: float | None = None
    spent_usd: float = 0.0
    outcomes: Counter[str] = field(default_factory=Counter)
    failure_streak: int = 0
    pauses_in_a_row: int = 0
    pause: asyncio.Lock = field(default_factory=asyncio.Lock)  # one pause at a time

    @property
    def stop_reason(self) -> str | None:
        """Why no more jobs should be sent, or None while the run can go on."""
        if self.max_run_usd is not None and self.spent_usd >= self.max_run_usd:
            return f"reached the ${self.max_run_usd:.2f} Gemini budget for this run"
        if self.pauses_in_a_row >= MAX_PAUSES_IN_A_ROW:
            return "Gemini kept failing after several pauses; check access and credit"
        return None

    def failed(self) -> None:
        self.failure_streak += 1

    def succeeded(self) -> None:
        self.failure_streak = 0
        self.pauses_in_a_row = 0

    async def wait_if_failing(self) -> None:
        """Pause all calls for a while after many failures in a row, e.g. a quota burst."""
        async with self.pause:
            if self.failure_streak < PAUSE_AFTER_FAILURES or self.stop_reason is not None:
                return
            logger.warning("%d jobs failed in a row; pausing %d s", self.failure_streak, PAUSE_S)
            await asyncio.sleep(PAUSE_S)
            self.failure_streak = 0
            self.pauses_in_a_row += 1


async def run_in_rounds(
    state: BatchState,
    jobs: Sequence[JobT],
    run_job: Callable[[JobT], Awaitable[str]],
    max_concurrency: int,
    name: Callable[[JobT], str],
) -> None:
    """Run every job, then retry the failed ones in later rounds; count outcomes in state.

    A job fails by returning "failed" or raising; name(job) labels it in the log.
    """
    pending = list(jobs)
    for round_number in range(RETRY_ROUNDS + 1):
        if round_number:
            wait_s = RETRY_WAIT_S * 2 ** (round_number - 1)
            logger.info(
                "Retry round %d of %d: %d jobs, after %d s",
                round_number, RETRY_ROUNDS, len(pending), wait_s,
            )  # fmt: skip
            await asyncio.sleep(wait_s)
            state.failure_streak = 0
        results = await gather_bounded(pending, run_job, max_concurrency)
        failed = []
        for job, result in zip(pending, results, strict=True):
            if isinstance(result, Exception):
                # e.g. an unreadable file or a failed Drive call; Gemini errors are caught inside
                logger.warning("%s: %s: %s", name(job), type(result).__name__, result)
                failed.append(job)
            elif result == "failed":
                failed.append(job)
            else:
                state.outcomes[result] += 1
        state.outcomes["retried"] += len(pending) if round_number else 0
        pending = failed
        if not pending or state.stop_reason is not None:
            break
    state.outcomes["failed"] += len(pending)
