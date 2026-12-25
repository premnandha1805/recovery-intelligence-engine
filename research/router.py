"""One decision path for all seven policies. A router lives for one invoice."""
from collections.abc import Callable
from math import isclose, isfinite

from policy.cost_config import ACTION_COSTS
from research.actions import CANDIDATES, NUDGE, RETRY, STOP, WAIT, State, eligible
from research.environment import Decision
from research.history import PROFILES

POLICIES = ("always_retry", "simple", "never", "always", "uncertainty",
            "unrestricted", "proposed")


def lookup_gain(values, weights, allowed):
    rows = list(zip(weights, values, strict=True))
    if (not rows or not allowed or any(p < 0 or not isfinite(p) for p, _ in rows)
            or abs(sum(weights) - 1) >= 1e-9):
        raise ValueError("Expected eligible actions and normalized history weights")
    before = max(sum(p * row[a] for p, row in rows) for a in allowed)
    after = sum(p * max(row[a] for a in allowed) for p, row in rows)
    return max(0.0, after - before)


def best(values, allowed):
    return max(allowed, key=lambda a: (values[CANDIDATES.index(a)], -ACTION_COSTS[a]))


class Router:
    def __init__(self, policy: str, fee: int, threshold: float, read: Callable[[], str]):
        if policy not in POLICIES:
            raise ValueError(policy)
        self.policy, self.fee, self.threshold = policy, fee, threshold
        self.read = read
        self.profile = "unknown"

    def decide(self, state: State, prediction=None) -> Decision:
        allowed = eligible(state)
        if not allowed:
            raise ValueError("No decision on a closed invoice")
        if STOP in allowed:
            return Decision(STOP, "failed cycle limit", profile=self.profile)
        fallback = RETRY if RETRY in allowed else WAIT
        if self.policy == "always_retry":
            return Decision(fallback, "retry if allowed")
        gain = None
        if self.policy == "simple":
            before = fallback
            trigger = NUDGE in allowed
        else:
            values, weights = prediction
            expected = [sum(p * v for p, v in zip(weights, col, strict=True))
                        for col in zip(*values, strict=True)]
            before = best(expected, allowed)
            trigger = self.policy == "always"
            if self.profile == "unknown":
                indices = [CANDIDATES.index(a) for a in allowed]
                if self.policy == "uncertainty" and len(indices) > 1:
                    top = sorted((expected[i] for i in indices), reverse=True)
                    trigger = top[0] - top[1] <= self.threshold
                if self.policy in ("unrestricted", "proposed"):
                    priced = range(len(CANDIDATES)) if self.policy == "unrestricted" else indices
                    gain = lookup_gain(values, weights, priced)
                    trigger = gain > self.fee and not isclose(gain, self.fee, abs_tol=1e-10)

        lookup = self.profile == "unknown" and trigger
        if lookup:
            try:
                self.profile = self.read()
            except TimeoutError:
                self.profile = "unavailable"
        action = before
        if self.profile in PROFILES:
            if self.policy == "simple":
                if self.profile == "high" and NUDGE in allowed:
                    action = NUDGE
            else:
                action = best(values[PROFILES.index(self.profile)], allowed)
        reason = ("read" if lookup else "skip" if self.profile == "unknown" else "cached")
        if self.profile == "unavailable":
            reason += " unavailable, fallback"
        return Decision(action, f"{self.policy}: {reason}", before, gain, lookup, self.profile)
