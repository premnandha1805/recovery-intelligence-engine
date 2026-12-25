from dataclasses import replace
from unittest.mock import Mock

import pytest

from research.actions import NUDGE, RETRY, STOP, WAIT, State
from research.environment import Environment, Invoice
from research.router import Router, lookup_gain

VALUES = [[20, 40, 70], [20, 40, 0]]
PRED = (VALUES + [[20, 40, 0]], [.5, .5, 0])
S = State(999, "card", "bank_decline", 0, 0, 0, True, 1, "failed", 0, 0, 0, 0)


def test_example():
    assert lookup_gain(VALUES, [.5, .5], [0, 1, 2]) == 15
    assert lookup_gain(VALUES, [.5, .5], [0, 1]) == 0
    assert lookup_gain(VALUES, [.5, .5], [0]) == 0
    for invalid in ([.5], [-1, 2], [.2, .2]):
        with pytest.raises(ValueError):
            lookup_gain(VALUES, invalid, [0, 1])


def test_ties_and_terminal():
    reader = Mock(return_value="high")
    router = Router("proposed", 15, 10, reader)
    assert router.decide(S, PRED).action == RETRY
    assert router.decide(S, ([[40]*3]*3, [.5, .5, 0])).action == WAIT
    assert router.decide(replace(S, streak=3)).action == STOP
    with pytest.raises(ValueError):
        router.decide(replace(S, status="paid"))
    reader.assert_not_called()


def test_control_differs_only_in_pricing():
    limited = replace(S, cap=0)
    decisions = [Router(p, 2, 10, lambda: "high").decide(limited, PRED)
                 for p in ("proposed", "unrestricted")]
    assert [d.lookup for d in decisions] == [False, True]
    assert [d.action for d in decisions] == [RETRY, RETRY]


def test_caching_and_final_authorization():
    reader = Mock(return_value="high")
    router = Router("proposed", 2, 10, reader)
    d = router.decide(S, PRED)
    assert d.action == NUDGE and d.before == RETRY and d.lookup
    assert not router.decide(S, PRED).lookup
    limited = replace(S, consent=False)
    assert router.decide(limited, PRED).action == RETRY
    reader.assert_called_once()
    env = Environment(Invoice(1, "A", 0, limited, .5, .2, .1), "demo", "proposed", 2)
    row = env.step(0, d)
    assert row["blocked"] and row["executed"] == WAIT and row["action_cost"] == 0
    assert row["lookup_fee"] == 2


def test_outage_consumes_read_and_fee(monkeypatch):
    monkeypatch.setattr("research.environment._settles", lambda *args: False)
    reader = Mock(side_effect=TimeoutError)
    router = Router("always", 2, 10, reader)
    env = Environment(Invoice(1, "A", 0, S, .5, .2, .1), "demo", "always", 2)
    first = router.decide(S, PRED)
    assert first.profile == "unavailable" and first.action == RETRY
    assert env.step(0, first)["lookup_fee"] == 2
    with pytest.raises(ValueError):
        env.step(1, first)
    assert env.step(1, router.decide(env.state, PRED))["lookup_fee"] == 0
    reader.assert_called_once()


def test_single_choice_and_simple():
    assert not Router("uncertainty", 2, 100, lambda: "high").decide(
        replace(S, retries=3), PRED).lookup
    simple = Router("simple", 2, 0, lambda: "high")
    assert not simple.decide(replace(S, recent=2)).lookup
    assert simple.decide(S).action == NUDGE
