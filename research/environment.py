"""A single invoice with common, private random numbers across policies."""
from dataclasses import dataclass, replace
from random import Random

from models.schemas import Action
from policy.cost_config import ACTION_COSTS
from policy.limits import INTERVENTION_WINDOW_DAYS
from research.actions import DAYS, NUDGE, RETRY, STOP, WAIT, State, effects, eligible
from simulator.config import ATTEMPT_DECAY_PER_CYCLE, ATTEMPT_MODIFIER, REASON_MODIFIER


@dataclass(frozen=True)
class Invoice:
    seed: int
    customer: str
    cycle: int
    initial: State
    natural: float
    retry_response: float
    nudge_response: float


@dataclass(frozen=True)
class Decision:
    action: Action
    reason: str
    before: Action | None = None
    gain: float | None = None
    lookup: bool = False
    profile: str = "unknown"


def _settles(invoice: Invoice, s: State, action: Action) -> bool:
    rng = Random(f"{invoice.seed}/{invoice.customer}/{invoice.cycle}/{s.step}/outcome")
    decay = min((s.periods - s.settled_before) * ATTEMPT_DECAY_PER_CYCLE, 0.4)
    natural = (invoice.natural + REASON_MODIFIER[s.reason] +
               ATTEMPT_MODIFIER[s.step + 1] - decay + rng.gauss(0, 0.02))
    # Draw both shocks before the shared uniform, regardless of execution.
    response = {WAIT: 0, RETRY: invoice.retry_response + rng.gauss(0, 0.02),
                NUDGE: invoice.nudge_response + rng.gauss(0, 0.02)}
    return rng.random() < min(0.99, max(0.01, natural + response[action]))


class Environment:
    """One instance owns one (run, policy, seed, customer, cycle) ledger."""

    def __init__(self, invoice: Invoice, run: str, policy: str, fee: int = 0):
        self._invoice = invoice
        self.run, self.policy, self.fee = run, policy, fee
        self.ledger = {}
        self._active_days = []
        self._read = False
        self.state = invoice.initial

    def reset(self) -> State:
        if self.ledger:
            raise RuntimeError("Start a new run to preserve the existing ledger")
        return self.state

    def step(self, version: int, decision: Decision) -> dict:
        if version in self.ledger:
            return self.ledger[version].copy()
        s = self.state
        allowed = eligible(s)
        if not allowed or version != s.step:
            raise ValueError("Terminal invoice or incorrect version")
        if decision.lookup and (self._read or STOP in allowed):
            raise ValueError("Repeated or terminal lookup")
        self._read |= decision.lookup
        # Final authorization uses the latest state, independent of the router.
        action = decision.action if decision.action in allowed else allowed[0]
        blocked = action != decision.action
        paid = action != STOP and _settles(self._invoice, s, action)
        day = DAYS[version]
        retries, reminders = effects(action)
        if retries:
            self._active_days.append(day)
        status = ("paid" if paid else "stopped" if action == STOP else
                  "expired" if version + 1 == len(DAYS) else "failed")
        inv = self._invoice
        row = dict(run=self.run, policy=self.policy, seed=inv.seed, customer=inv.customer,
                   cycle=inv.cycle, version=version, day=day, **vars(s),
                   allowed="|".join(a.value for a in allowed),
                   before=(decision.before or decision.action).value, gain=decision.gain,
                   lookup=int(decision.lookup), profile=decision.profile,
                   lookup_fee=self.fee if decision.lookup else 0,
                   proposed=decision.action.value, executed=action.value,
                   decision_reason="final guard: ineligible" if blocked else decision.reason,
                   blocked=int(blocked), action_cost=ACTION_COSTS[action],
                   credit=s.amount if paid else 0, result=status)
        self.ledger[version] = row
        next_day = DAYS[version + 1] if status == "failed" else day
        recent = sum(next_day - INTERVENTION_WINDOW_DAYS < d < next_day
                     for d in self._active_days)
        self.state = replace(s, status=status, step=version + 1,
                             retries=s.retries + retries if s.retries is not None else None,
                             reminders=s.reminders + reminders if s.reminders is not None else None,
                             recent=recent if s.recent is not None else None)
        return row.copy()
