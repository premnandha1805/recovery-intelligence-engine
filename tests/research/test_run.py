from copy import deepcopy

import pytest

from research.actions import NUDGE, State
from research.environment import Decision, Environment, Invoice
from research.run import check, net, scenarios


def test_independent_audit(monkeypatch):
    monkeypatch.setattr("research.environment._settles", lambda *args: False)
    state = State(999, "upi", "bank_decline", 0, 0, 0, True, 1, "failed", 0, 0, 0, 0)
    env = Environment(Invoice(1, "a", 0, state, .4, 0, 0), "demo", "simple", 2)
    rows = [env.step(i, Decision(NUDGE, "attempt", lookup=i == 0)) for i in range(4)]
    check(rows)
    assert net(rows) == -17
    for change in [dict(executed="RETRY_NUDGE", action_cost=15, allowed="RETRY_NUDGE"),
                   dict(lookup=1), dict(credit=999), dict(result="paid", credit=999),
                   dict(step=0), dict(recent=0)]:
        corrupt = deepcopy(rows)
        corrupt[1].update(change)
        with pytest.raises(ValueError):
            check(corrupt)


def test_grid():
    config = dict(caps=[0, 1, 2], fees=[0, 2, 10], primary=dict(cap=1, fee=2), outage=.2)
    grid = dict(scenarios(config))
    assert len(grid) == 10
    assert grid["outage"] == dict(cap=1, fee=2, outage=.2)
