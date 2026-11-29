import asyncio

import pytest

from steel_slag_slm.pipelines import gemini_batches
from steel_slag_slm.pipelines.gemini_batches import BatchState, run_in_rounds


def test_failed_jobs_are_retried_in_later_rounds(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: dict[str, int] = {}

    async def flaky(job: str) -> str:
        attempts[job] = attempts.get(job, 0) + 1
        if job == "W2" and attempts[job] < 3:
            return "failed"  # e.g. a quota error, gone by the second retry round
        if job == "W3":
            raise OSError("Drive unreachable")
        return "written"

    monkeypatch.setattr(gemini_batches, "RETRY_WAIT_S", 0)
    state = BatchState()

    asyncio.run(run_in_rounds(state, ["W1", "W2", "W3"], flaky, 2, name=str))

    assert attempts == {"W1": 1, "W2": 3, "W3": 1 + gemini_batches.RETRY_ROUNDS}
    assert state.outcomes["written"] == 2
    assert state.outcomes["failed"] == 1


def test_budget_stops_the_run() -> None:
    state = BatchState(max_run_usd=1.0, spent_usd=1.2)

    assert state.stop_reason is not None and "budget" in state.stop_reason
