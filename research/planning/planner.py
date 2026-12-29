"""Exact finite-horizon solver for the main setting only.

Before settlement every previous action has failed. Its ternary prefix and
one of four read states therefore encode the posterior exactly. A fixed
signal likelihood commutes with all the action failure likelihoods.
"""
from dataclasses import dataclass
from itertools import product
import numpy as np

from research.reliability.fit import DAYS
from research.reliability.policy import COST, Condition, mask, update
from policy.limits import INTERVENTION_WINDOW_DAYS

CFG = Condition()
CAL = CFG.calendar
AMOUNTS = np.array([499, 999, 1999, 4999])
UNUSED, EMPTY, LOW, HIGH = range(4)
S = (1 - CFG.timeout) * (1 - CFG.missing)
COSTS = COST + np.array([0., 0., CFG.burden])  # One reminder at most.
TYPES = np.array(list(product(range(4), AMOUNTS, [0, 1])))
X, M, CONSENT = TYPES.T


def type_index(x, amount, consent):
    idx = np.searchsorted(AMOUNTS, amount)
    if not np.isin(amount, AMOUNTS).all():
        raise ValueError("Unknown amount")
    return 8*x + 2*idx + consent.astype(int)


@dataclass
class Plan:
    buy: np.ndarray
    action: np.ndarray
    initial: np.ndarray


def solve(prior, forecasts, calendar=CAL, fee=CFG.fee):
    """Solve all public types together. Rows encode prefixes starting with 1."""
    if not calendar or tuple(sorted(set(calendar))) != tuple(calendar) or not set(calendar) <= set(CAL):
        raise ValueError("Use increasing dates from the main calendar")
    shape = (2 * 3**(len(calendar)-1), len(TYPES))
    buy = np.zeros(shape, bool)
    action = np.zeros((*shape, 4), np.int8)
    error = CFG.flip

    def visit(i, code, b, retries, reminded):
        if i == len(calendar):
            return 0.
        day = calendar[i]
        recent = sum(day-d < INTERVENTION_WINDOW_DAYS for d in retries)
        legal = mask(np.ones(len(X), bool), CONSENT.astype(bool), CFG.cap,
                     int(reminded), len(retries), recent)
        # b is the belief given the failed actions alone.
        beliefs = np.column_stack([b, b, update(b, 1-error, error), update(b, error, 1-error)])
        best = np.full(beliefs.shape, -np.inf)
        for a in range(3):
            if not legal[:, a].any():
                continue
            p0, p1 = forecasts[X, :, DAYS.index(day), a].T
            chance = p0[:, None] + beliefs*(p1-p0)[:, None]
            nxt = visit(i+1, 3*code+a, update(b, 1-p0, 1-p1),
                        retries + ((day,) if a else ()), reminded or a == 2)
            value = M[:, None]*chance - COSTS[a] + (1-chance)*nxt
            better = legal[:, a, None] & (value > best)
            action[code][better] = a
            best[better] = value[better]
        # A missing reply exhausts the budget. Skipping preserves the option.
        q = error + b*(1 - 2*error)
        read = (1-S)*best[:, EMPTY] + S*((1-q)*best[:, LOW]+q*best[:, HIGH]) - fee
        buy[code] = read > best[:, UNUSED] + 1e-9
        best[:, UNUSED] = np.where(buy[code], read, best[:, UNUSED])
        return best

    initial = visit(0, 1, prior[X], (), False)
    return Plan(buy, action, initial)

