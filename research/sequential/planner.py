"""Exact finite-horizon planning under fitted probabilities, with one optional read.

Each child is reached only on failure. Successful paths terminate immediately.
The planner receives no invoice ID, simulator traits, event rows or outcome draws.
"""
from dataclasses import dataclass, replace
from math import isfinite

from models.schemas import Action
from policy.cost_config import ACTION_COSTS
from policy.limits import INTERVENTION_WINDOW_DAYS
from research.actions import DAYS, STOP, State, effects, eligible
from research.environment import Decision
from research.history import PROFILES

TOL = 1e-9


@dataclass(frozen=True)
class Choice:
    action: Action
    value: float


@dataclass
class Plan:
    state: State
    belief: tuple
    known: tuple[Choice, ...]
    never: Choice
    defer: Choice
    read_value: float
    children: dict[Action, "Plan"]

    @property
    def value(self):
        return max(self.read_value, self.defer.value)

    def decide(self, mode, profile, read):
        """Return a decision plus cached profile. An unavailable read exhausts the budget."""
        if mode not in {"adaptive", "commit", "always", "never"}:
            raise ValueError("Unknown planner mode")
        if self.never.action == STOP:
            return Decision(STOP, "cycle limit", profile=profile)
        before = self.defer if mode == "adaptive" else self.never
        margin = self.read_value - before.value
        fetch = profile == "unknown" and (
            mode == "always" or
            (mode == "adaptive" and margin > TOL) or
            (mode == "commit" and self.state.step == 0 and margin > TOL)
        )
        if fetch:
            try:
                profile = read()
            except TimeoutError:
                profile = "unavailable"
        if profile in PROFILES:
            action = self.known[PROFILES.index(profile)].action
            reason = "read" if fetch else "cached"
        elif profile == "unavailable":
            action, reason = self.never.action, "read failed, budget spent"
        elif profile == "unknown":
            action = before.action
            reason = "defer" if mode == "adaptive" else "no read"
        else:
            raise ValueError("Invalid profile")
        return Decision(action, reason, before.action, margin, fetch, profile)


def successor(s, action, active):
    """Public state if this action fails. Preserve actual dates at the open boundary."""
    if action not in eligible(s) or action == STOP or s.step + 1 >= len(DAYS):
        raise ValueError("No such continuation")
    retry, reminder = effects(action)
    dates = active + (DAYS[s.step],) if retry else active
    day = DAYS[s.step + 1]
    recent = sum(day - INTERVENTION_WINDOW_DAYS < d < day for d in dates)
    return replace(s, step=s.step+1, retries=s.retries+retry, recent=recent,
                   reminders=s.reminders+reminder), dates


def build(state, prior, probabilities, fee, outage=0):
    """Construct a contingent policy from a confirmed new failure."""
    if (state.step != 0 or state.status != "failed" or
            (state.retries, state.recent, state.reminders) != (0, 0, 0)
            or type(state.consent) is not bool or type(state.cap) is not int or state.cap < 0
            or type(state.streak) is not int or state.streak < 0 or state.amount <= 0):
        raise ValueError("Expected a complete, newly failed invoice")
    if (len(prior) != len(PROFILES) or any(p < 0 or not isfinite(p) for p in prior)
            or abs(sum(prior)-1) > TOL or not 0 <= outage <= 1 or not isfinite(fee) or fee < 0):
        raise ValueError("Invalid model prior, fee or outage")
    if state.periods == 0 or not state.consent:
        prior = tuple(float(h == "none") for h in PROFILES)

    def visit(s, weights, dates):
        actions = eligible(s)
        if actions == (STOP,):
            stop = Choice(STOP, 0.)
            return Plan(s, weights, (stop,)*3, stop, stop, 0., {})
        known = [None] * len(PROFILES)
        never = defer = None
        children = {}
        # eligible() orders equal-valued alternatives by increasing cost.
        for action in actions:
            ps = probabilities(s, action)
            if len(ps) != len(weights) or any(not 0 <= p <= 1 for p in ps):
                raise ValueError("Invalid payment predictions")
            fail = tuple(w * (1-p) for w, p in zip(weights, ps))
            survival = sum(fail)
            child = None
            if s.step+1 < len(DAYS):
                posterior = tuple(x/survival for x in fail) if survival else weights
                nxt, active = successor(s, action, dates)
                child = children[action] = visit(nxt, posterior, active)
            cost = ACTION_COSTS[action]
            for i, p in enumerate(ps):
                q = s.amount*p - cost + ((1-p)*child.known[i].value if child else 0)
                if known[i] is None or q > known[i].value + TOL:
                    known[i] = Choice(action, q)
            immediate = s.amount * (1-survival) - cost
            without = immediate + (survival * child.never.value if child else 0)
            later = immediate + (survival * child.value if child else 0)
            if never is None or without > never.value + TOL:
                never = Choice(action, without)
            if defer is None or later > defer.value + TOL:
                defer = Choice(action, later)
        informed = sum(w*c.value for w, c in zip(weights, known))
        read_value = (1-outage)*informed + outage*never.value - fee
        return Plan(s, weights, tuple(known), never, defer, read_value, children)

    return visit(state, tuple(prior), ())
