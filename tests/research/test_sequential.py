from dataclasses import replace
from itertools import product
from unittest.mock import Mock

import pytest

from research.actions import DAYS, NUDGE, RETRY, STOP, WAIT, State, eligible
from research.environment import Decision, Environment, Invoice
from research.history import Event
from research.sequential.benchmark import POLICIES, replay, tool
from research.sequential.planner import build, successor


S = State(100, "card", "bank_decline", 1, 1, 0, True, 1, "failed", 0, 0, 0, 0)
W = (.5, .5, 0)


def response(s, a):
    # Days 0, 2 and 7 have equal odds under every action.
    if s.step < 3:
        return (.5, .5, .5)
    return {WAIT: (0., 0., 0.), RETRY: (0., 1., 0.), NUDGE: (1., 0., 0.)}[a]


def test_defer_exact_value_and_fee_boundary():
    plan = build(S, W, response, 2)
    # Day 14: blind retry is worth 45, informed choice 90 before fee.
    # Three passive steps settle 7/8. Deferring incurs the fee only on survival.
    assert plan.never.value == 87.5 + 45/8
    assert plan.read_value == 87.5 + 90/8 - 2
    assert plan.value == 87.5 + 88/8
    assert plan.decide("commit", "unknown", lambda: "high").lookup
    read = Mock(return_value="high")
    for _ in range(3):
        assert not plan.decide("adaptive", "unknown", read).lookup
        plan = plan.children[WAIT]
    d = plan.decide("adaptive", "unknown", read)
    assert d.lookup and d.action == NUDGE
    read.assert_called_once()
    tied = build(S, W, response, 45)
    assert tied.value == tied.never.value


def test_belief_updates_only_on_failure():
    plan = build(S, W, lambda s, a: (.8, .2, 0), 2)
    assert plan.children[WAIT].belief == pytest.approx((.2, .8, 0))
    for child in plan.children.values():
        assert child.value >= child.never.value - 1e-9
    assert NUDGE not in plan.children[NUDGE].children


@pytest.mark.parametrize("update", [dict(retries=None), dict(step=1), dict(cap=-1),
                                     dict(status="pending"), dict(status="paid"), dict(consent=None)])
def test_no_plan_for_unverified_state(update):
    with pytest.raises(ValueError):
        build(replace(S, **update), W, response, 2)


def test_outage_cold_start_and_stop():
    cold = build(replace(S, periods=0, settled_before=0), W, response, 2)
    assert cold.belief == (0, 0, 1) and cold.value == cold.never.value
    offline = build(S, W, response, 2, outage=1)
    assert offline.value == offline.never.value
    stop = build(replace(S, streak=3), W, response, 2)
    assert stop.decide("always", "unknown", None).action == STOP
    assert not stop.children


def test_stale_and_missing():
    events = [Event("c", -90, NUDGE, .33, 0), Event("c", -60, NUDGE, .33, 1)]
    assert tool(events, "c", dict(outage=0)) == "high"
    assert tool(events, "c", dict(outage=0, lag_days=60)) == "low"
    with pytest.raises(TimeoutError):
        tool(events, "c", dict(outage=1))


@pytest.mark.parametrize("policy", POLICIES)
def test_replay_and_single_charge(monkeypatch, policy):
    monkeypatch.setattr("research.environment._settles", lambda *args: False)
    inv = Invoice(1, "c", 0, S, .4, .2, .1)
    read = Mock(side_effect=TimeoutError)
    rows = replay(inv, "case", {"fee": 2}, policy, build(S, W, response, 2), response, read, .2)
    assert sum(r["lookup_fee"] for r in rows) == 2 * read.call_count <= 2
    assert sum(r["executed"] == NUDGE for r in rows) <= 1
    assert rows[-1]["result"] == "expired" and all(not r["blocked"] for r in rows)


def test_exhaustive_public_transitions(monkeypatch):
    monkeypatch.setattr("research.environment._settles", lambda *args: False)
    for cap, consent, path in product(range(3), (True, False), product([WAIT, RETRY, NUDGE], repeat=4)):
        s = replace(S, cap=cap, consent=consent)
        env = Environment(Invoice(2, "c", 0, s, .3, .2, .1), "test", "policy")
        active = ()
        for i, a in enumerate(path):
            allowed = eligible(s)
            row = env.step(i, Decision(a, "test"))
            expected = a if a in allowed else WAIT
            assert row["executed"] == expected
            if i+1 < len(DAYS):
                s, active = successor(s, expected, active)
                assert env.state == s
        assert env.state.retries <= 3 and env.state.reminders <= cap
