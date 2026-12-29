"""Main-condition evaluator with matched draws and a lagged alarm."""
from dataclasses import dataclass
import numpy as np

from policy.limits import INTERVENTION_WINDOW_DAYS
from research.reliability.fit import DAYS, law
from research.reliability.policy import COST, mask, update, wants_read, choose
from . import balance
from .planner import CAL, CFG, EMPTY, LOW, HIGH, UNUSED, COSTS, type_index

FIXED = ("retry", "never", "eligible", "reliable", "plan_never", "plan")
FALLBACK = {"adaptive": "never", "adaptive_retry": "retry"}


@dataclass
class Monitor:
    alarm: int = 0
    required: int = 1
    consecutive: int = 0

    def select(self, fallback):
        return fallback if self.alarm else "reliable"

    def observe(self, batch, x, forecast, settled):
        if self.alarm:
            raise ValueError("Monitor has already stopped")
        residual = np.bincount(x, weights=settled-forecast, minlength=4)
        variance = np.bincount(x, weights=forecast*(1-forecast), minlength=4)
        score = np.sum(residual**2 / np.maximum(variance, 1e-12))
        self.consecutive = self.consecutive + 1 if score > 13.277 else 0
        if self.consecutive >= self.required:
            self.alarm = batch
        return score


def replay(world, pop, name, prior, table, plan=None, trace=None):
    if name not in FIXED:
        raise ValueError(name)
    x, m, high, consent = (pop[k] for k in ("x", "amount", "high", "consent"))
    n = len(x)
    types = type_index(x, m, consent)
    prefix = np.ones(n, int)
    state = np.full(n, EMPTY if name == "plan_never" else UNUSED)
    paid, topped, purchased = np.zeros((3, n), bool)
    contacts, attempts = np.zeros((2, n), int)
    b = prior[x].copy()
    history = []
    timeout, missing, flip = pop["answer"]
    for day in CAL:
        j = DAYS.index(day)
        ready = ~paid
        recent = sum((v for t, v in history if day-t < INTERVENTION_WINDOW_DAYS),
                     start=np.zeros(n, int))
        allowed = mask(ready, consent, 1, contacts, attempts, recent)
        pred = table[x, :, j, :]
        value = pred*m[:, None, None] - COSTS
        available = ready & (state == UNUSED)
        if name.startswith("plan"):
            buy = available & plan.buy[prefix, types]
        else:
            buy = available & wants_read(name, b, value, allowed, CFG, CFG.fee)
        if np.any(buy & purchased):
            raise AssertionError("Duplicate fee")
        purchased |= buy
        state[buy] = EMPTY
        valid = buy & (timeout >= CFG.timeout) & (missing >= CFG.missing)
        signal = np.where(valid, high ^ (flip < CFG.flip), -1)
        state[valid] = np.where(signal[valid], HIGH, LOW)
        error = 0 if name == "eligible" else CFG.flip
        like = np.where(signal == 1, 1-error, error)
        b = np.where(valid, update(b, 1-like, like), b)
        if name.startswith("plan"):
            a = np.where(ready, plan.action[prefix, types, state], 0)
        else:
            a = choose(name, b, value, allowed, signal)
        if not allowed[np.arange(n), a].all():
            raise AssertionError("Forbidden action")
        if world == "balance":
            event, topped = balance.settle(pop, day, a, topped)
        else:
            event = pop["settle"][j] < law(world, x, high, day, a, contacts)
        settled = ready & event
        if trace is not None:
            trace.append((day, buy.copy(), a.copy(), settled.copy()))
        probs = pred[np.arange(n), :, a]
        if day == 0:
            feedback = (x, (1-b)*probs[:, 0]+b*probs[:, 1], settled)
        b = np.where(ready & ~settled, update(b, 1-probs[:, 0], 1-probs[:, 1]), b)
        history.append((day, a > 0))
        paid |= settled
        contacts += a == 2
        attempts += a > 0
        prefix = 3*prefix + a
    net = m*paid - COST[1]*attempts - (COST[2]-COST[1])*contacts - CFG.fee*purchased
    return dict(utility=net-CFG.burden*contacts**2, net=net, paid=paid, reads=purchased,
                reminders=contacts, retries=attempts), feedback

