"""Public invoice state and all pilot eligibility checks."""
from dataclasses import dataclass

from models.schemas import Action
from policy.limits import (
    MAX_CONSECUTIVE_FAILURES, MAX_INTERVENTIONS_PER_WINDOW,
    MAX_RETRIES_PER_BILLING_CYCLE, RETRY_ACTIONS,
)

WAIT, RETRY, NUDGE, STOP = Action.WAIT, Action.RETRY, Action.RETRY_NUDGE, Action.STOP
CANDIDATES = (WAIT, RETRY, NUDGE)
DAYS = (0, 2, 7, 14)


@dataclass(frozen=True)
class State:
    amount: int
    method: str
    reason: str
    periods: int
    settled_before: int
    streak: int | None
    consent: bool | None
    cap: int | None
    status: str | None
    retries: int | None
    reminders: int | None
    recent: int | None
    step: int


def eligible(s: State) -> tuple[Action, ...]:
    if s.status in ("paid", "expired", "stopped"):
        return ()
    if s.streak is not None and s.streak >= MAX_CONSECUTIVE_FAILURES:
        return (STOP,)
    counters = (s.retries, s.recent, s.streak, s.reminders, s.cap)
    if (s.status != "failed" or type(s.consent) is not bool
            or any(type(n) is not int or n < 0 for n in counters)
            or s.retries >= MAX_RETRIES_PER_BILLING_CYCLE
            or s.recent >= MAX_INTERVENTIONS_PER_WINDOW):
        return (WAIT,)
    if not s.consent or s.reminders >= s.cap:
        return (WAIT, RETRY)
    return CANDIDATES


def effects(action: Action) -> tuple[int, int]:
    """Retry and reminder increments. Each retry counts as one intervention."""
    return int(action in RETRY_ACTIONS), int(action == NUDGE)
