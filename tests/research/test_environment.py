from dataclasses import replace

import pytest

from research.actions import DAYS, NUDGE, RETRY, STOP, WAIT, State, eligible
from research.environment import Decision, Environment, Invoice


@pytest.fixture
def invoice():
    s = State(999, "upi", "bank_decline", 0, 0, 0, True, 1, "failed", 0, 0, 0, 0)
    return Invoice(42, "42-1", 0, s, .4, .1, .2)


@pytest.mark.parametrize("name", ["retries", "reminders", "streak", "consent", "status", "recent", "cap"])
def test_missing_safety_data(invoice, name):
    assert eligible(replace(invoice.initial, **{name: None})) == (WAIT,)


def test_limits(invoice):
    s = invoice.initial
    assert eligible(replace(s, recent=2)) == (WAIT,)
    assert eligible(replace(s, retries=3)) == (WAIT,)
    assert eligible(replace(s, consent=False)) == (WAIT, RETRY)
    assert eligible(replace(s, reminders=1)) == (WAIT, RETRY)
    assert eligible(replace(s, status="paid")) == ()
    assert eligible(replace(s, streak=3)) == (STOP,)


def test_delayed_and_replay(invoice, monkeypatch):
    monkeypatch.setattr("research.environment._settles", lambda i, s, a: s.step == 1)
    env = Environment(invoice, "demo", "policy", 2)
    assert env.reset() == invoice.initial
    first = env.step(0, Decision(RETRY, "retry"))
    last = env.step(1, Decision(NUDGE, "read", lookup=True, profile="high"))
    assert env.step(1, Decision(WAIT, "duplicate")) == last
    assert len(env.ledger) == 2
    assert sum(r["credit"]-r["lookup_fee"]-r["action_cost"] for r in [first, last]) == 977
    assert (env.state.retries, env.state.reminders) == (2, 1)
    with pytest.raises(ValueError):
        env.step(2, Decision(RETRY, "late"))
    with pytest.raises(RuntimeError):
        env.reset()


def test_no_payment_and_blocked_costs(invoice, monkeypatch):
    monkeypatch.setattr("research.environment._settles", lambda *args: False)
    env = Environment(invoice, "demo", "policy")
    rows = [env.step(j, Decision(a, "test")) for j, a in
            enumerate([NUDGE, RETRY, RETRY, RETRY])]
    assert [r["day"] for r in rows] == list(DAYS)
    assert [r["recent"] for r in rows] == [0, 1, 1, 0]
    assert rows[-1]["blocked"] and rows[-1]["action_cost"] == 0
    assert env.state.status == "expired" and not any(r["credit"] for r in rows)


def test_immediate_passive_payment_and_stop(invoice, monkeypatch):
    monkeypatch.setattr("research.environment._settles", lambda *args: True)
    env = Environment(invoice, "demo", "policy")
    assert env.step(0, Decision(WAIT, "passive"))["credit"] == 999
    assert eligible(env.state) == ()
    stopped = replace(invoice, initial=replace(invoice.initial, streak=3))
    row = Environment(stopped, "demo", "policy").step(0, Decision(RETRY, "invalid"))
    assert row["result"] == "stopped" and row["credit"] == row["action_cost"] == 0


def test_seed_replay(invoice):
    def trace():
        env = Environment(invoice, "demo", "policy")
        while eligible(env.state):
            env.step(env.state.step, Decision(RETRY, "retry"))
        return env.ledger
    assert trace() == trace()
