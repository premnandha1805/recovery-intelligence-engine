"""One-step acquisition and authorization. No simulator outcomes enter this file."""
from dataclasses import dataclass, replace
import numpy as np

from policy.cost_config import ACTION_COSTS
from policy.limits import MAX_INTERVENTIONS_PER_WINDOW, MAX_RETRIES_PER_BILLING_CYCLE
from research.actions import CANDIDATES, DAYS

COST = np.array([ACTION_COSTS[a] for a in CANDIDATES])
POLICIES = ("retry", "simple", "never", "always", "skip", "unrestricted",
            "eligible", "availability", "reliable")


@dataclass(frozen=True)
class Condition:
    calendar: tuple = (0, 1, 3, 5, 7, 14)
    cap: int = 1
    fee: float = 8
    timeout: float = .30
    missing: float = .10  # conditional on a timely response
    flip: float = .20  # stale response signal is wrong with this probability
    burden: float = 5
    churn_loss: float = 0
    withdraw: bool = False
    changing_cap: bool = False
    dynamic_fee: bool = False
    delay: float = 0

    def __post_init__(self):
        if any(not 0 <= p <= 1 for p in (self.timeout, self.missing, self.flip, self.delay)):
            raise ValueError("Invalid probability")
        if type(self.cap) is not int or self.cap < 0 or not all(
                np.isfinite(z) and z >= 0 for z in (self.fee, self.burden, self.churn_loss)):
            raise ValueError("Invalid limit or price")
        if self.calendar not in ((0, 1, 3, 5, 7, 14), DAYS):
            raise ValueError("Unknown calendar")


def conditions():
    c = Condition()
    return dict(main=c, clean=replace(c, timeout=0, missing=0, flip=0),
                timeout_only=replace(c, missing=0, flip=0),
                missing_only=replace(c, timeout=0, flip=0),
                stale_only=replace(c, timeout=0, missing=0),
                blind=replace(c, flip=.5), no_contact=replace(c, cap=0),
                two=replace(c, cap=2), sparse=replace(c, calendar=DAYS),
                cheap=replace(c, fee=2), costly=replace(c, fee=30),
                variable=replace(c, dynamic_fee=True),
                withdrawal=replace(c, cap=2, withdraw=True),
                changing=replace(c, changing_cap=True),
                pending=replace(c, delay=.5), churn=replace(c, cap=2, churn_loss=500),
                **{f"burden_{b}": replace(c, cap=2, burden=b) for b in (0, 20, 60, 120)},
                joint=replace(c, changing_cap=True, withdraw=True, dynamic_fee=True,
                              delay=.5, churn_loss=500))


def mask(confirmed_failure, consent, cap, contacts, retries, recent):
    active = (confirmed_failure & (retries < MAX_RETRIES_PER_BILLING_CYCLE)
              & (recent < MAX_INTERVENTIONS_PER_WINDOW))
    return np.column_stack((np.ones_like(active), active, active & consent & (contacts < cap)))


def churn(n):
    """Assumed excess attrition risk, not observed churn."""
    return 1 - .97**n


def update(b, low, high):
    """Posterior high-profile mass given likelihoods of an observation."""
    denominator = (1-b)*low + b*high
    return np.divide(b*high, denominator, out=b.copy(), where=denominator > 0)


def quote(b, value, allowed, error):
    """Return nonnegative gross information value including possible signal error."""
    joint0 = value[:, 0] * (1-b[:, None])
    joint1 = value[:, 1] * b[:, None]

    def best(v):
        return np.where(allowed, v, -np.inf).max(axis=1)

    gain = best((1-error)*joint0 + error*joint1) + best(error*joint0 + (1-error)*joint1)
    return np.maximum(gain - best(joint0 + joint1), 0)


def wants_read(name, b, value, allowed, cfg, fee):
    """Caller enforces terminal, pending and one-attempt limits."""
    if name not in POLICIES:
        raise ValueError(name)
    if name in ("retry", "never", "always"):
        return np.full(len(b), name == "always")
    if name == "simple":
        return allowed[:, 2].copy()
    priced = np.ones_like(allowed) if name == "unrestricted" else allowed
    gain = quote(b, value, priced, cfg.flip if name == "reliable" else 0)
    if name in ("availability", "reliable"):
        gain *= (1-cfg.timeout)*(1-cfg.missing)
    buy = gain > fee + 1e-9
    return buy & allowed[:, 2] if name == "skip" else buy


def choose(name, b, value, allowed, signal):
    if name in ("retry", "simple"):
        remind = allowed[:, 2] & (signal == 1) & (name == "simple")
        return np.where(remind, 2, allowed[:, 1].astype(int))
    expected = (1-b[:, None])*value[:, 0] + b[:, None]*value[:, 1]
    return np.where(allowed, expected, -np.inf).argmax(axis=1)
