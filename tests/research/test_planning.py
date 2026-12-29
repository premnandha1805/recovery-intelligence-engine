"""Structural checks with no tree learners or live services."""
import numpy as np
import pytest

from research.reliability.fit import DAYS
from research.reliability.simulate import population, run
from research.planning import balance
from research.planning.planner import (CFG, COSTS, EMPTY, UNUSED, M, CONSENT,
                                       TYPES, S, solve, type_index)
from research.planning.replay import Monitor, replay

PRIOR = np.array([.25, .45, .55, .75])
TABLE = np.random.default_rng(17).uniform(.04, .6, (4, 2, len(DAYS), 3))


def scalar_optimum(x, amount, consent, b, dates, available):
    # Independent two-date recursion, explicitly branching on replies at the
    # purchase time instead of commuting likelihoods along the prefix.
    if not dates:
        return 0.

    def skip(belief, unused):
        values = []
        for a in range(3 if consent else 2):
            low, high = TABLE[x, :, DAYS.index(dates[0]), a]
            p = low*(1-belief) + high*belief
            posterior = belief*(1-high)/(1-p)
            future = scalar_optimum(x, amount, consent and a != 2, posterior, dates[1:], unused)
            values.append(amount*p-COSTS[a]+(1-p)*future)
        return max(values)

    if not available:
        return skip(b, False)
    q = b*.8+(1-b)*.2
    read = (1-S)*skip(b, False)+S*(q*skip(.8*b/q, False)+(1-q)*skip(.2*b/(1-q), False))
    return max(skip(b, True), read-CFG.fee)


def test_explicit_bellman_solution():
    result = solve(PRIOR, TABLE, (0, 1))
    for idx, (x, m, consent) in enumerate(TYPES):
        for state in (UNUSED, EMPTY):
            expected = scalar_optimum(x, m, consent, PRIOR[x], (0, 1), state == UNUSED)
            assert result.initial[idx, state] == pytest.approx(expected, abs=1e-8)


def test_type_and_option_value():
    np.testing.assert_array_equal(type_index(TYPES[:, 0], M, CONSENT), np.arange(32))
    with pytest.raises(ValueError):
        type_index(np.array([0]), np.array([500]), np.array([True]))
    plan = solve(PRIOR, TABLE)
    assert (plan.initial[:, UNUSED] >= plan.initial[:, EMPTY]-1e-9).all()
    assert not solve(PRIOR, TABLE, fee=1e6).buy.any()
    assert not solve(PRIOR, TABLE*0+.23, fee=0).buy.any()


@pytest.mark.parametrize("name", ["reliable", "eligible", "never", "retry"])
def test_agreement_with_original_simulator(name):
    pop = population(481, 320, "fatigue")
    original = run("fatigue", pop, CFG, name, PRIOR, TABLE)
    data, _ = replay("fatigue", pop, name, PRIOR, TABLE)
    for key in data:
        np.testing.assert_array_equal(data[key], original[key])


def test_planning_permissions_and_accounting():
    pop = population(270, 300, "reference")
    pop["settle"][:] = 1
    pop["answer"][0] = 0  # every attempted lookup times out
    trace = []
    data, _ = replay("reference", pop, "plan", PRIOR, TABLE, solve(PRIOR, TABLE), trace)
    assert not data["paid"].any()
    assert not data["reminders"][~pop["consent"]].any()
    assert np.all(data["reminders"] <= 1)
    assert np.all(data["retries"] <= 3)
    assert np.all(sum(row[1].astype(int) for row in trace) <= 1)
    assert data["reads"].any()
    for day, _, _, _ in trace:
        assert np.all(sum((a > 0).astype(int) for d, _, a, _ in trace if day-7 < d <= day) <= 2)
    np.testing.assert_allclose(data["utility"], -8.*data["reads"]-5*data["retries"]
                               -15*data["reminders"])


def test_shift_uses_only_completed_feedback():
    monitor = Monitor()
    x = np.repeat(np.arange(4), 100)
    p = np.full(len(x), .5)
    assert monitor.observe(1, x, p, np.arange(len(x)) % 2) == 0
    assert monitor.select("never") == "reliable"
    monitor.observe(2, x, p, np.ones(len(x)))
    assert monitor.alarm == 2
    assert monitor.select("never") == "never"
    assert monitor.select("retry") == "retry"
    with pytest.raises(ValueError):
        monitor.observe(3, x, p, np.zeros(len(x)))


def test_persistent_transfer_and_no_settlement_before_funding():
    pop = balance.generate(35, 3)
    pop["opening"][:] = .5
    pop["topup"][:] = 0
    pop["channel"][:] = 0
    pop["payday"][:] = 4
    success, topped = balance.settle(pop, 0, np.array([0, 1, 2]), np.zeros(3, bool))
    assert success.tolist() == [False, False, True]
    again, _ = balance.settle(pop, 1, np.zeros(3), topped)
    np.testing.assert_array_equal(success, again)


def test_consecutive_warnings_reset_after_quiet_batch():
    monitor = Monitor(required=2)
    x = np.repeat(np.arange(4), 100)
    p = np.full(len(x), .5)
    for batch in range(1, 5):
        assert monitor.select("never") == "reliable"
        y = np.arange(len(x)) % 2 if batch == 2 else np.ones(len(x))
        monitor.observe(batch, x, p, y)
    assert monitor.alarm == 4
    assert monitor.select("never") == "never"

