from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from research.actions import CANDIDATES, State, eligible
from research.reliability.audit import check
from research.reliability.fit import DAYS
from research.reliability.policy import (Condition, POLICIES, conditions, mask,
                                         quote, update, wants_read)
from research.reliability.simulate import population, run


def test_guard_matches_existing_authorizer():
    for consent, cap, contacts, retries, recent in product([True, False], range(3), range(3),
                                                         range(4), range(3)):
        s = State(999, "card", "decline", 1, 0, 0, consent, cap, "failed", retries=retries,
                  reminders=contacts, recent=recent, step=0)
        actual = mask(*map(np.array, [[True], [consent], [cap], [contacts], [retries], [recent]]))
        assert tuple(a for a, ok in zip(CANDIDATES, actual[0]) if ok) == eligible(s)


def test_example_and_action_removal():
    b = np.array([.5])
    v = np.array([[[20., 0, 50], [0., 20, 50]]])
    permitted = np.array([[True, True, False]])
    assert quote(b, v, permitted, 0) == 10
    assert quote(b, v, ~np.zeros_like(permitted), 0) == 0
    assert quote(b, v, permitted, .5) == 0
    c = Condition(timeout=.30, missing=0, flip=0)
    for mode in POLICIES:
        assert wants_read(mode, b, v, permitted, c, 8)[0] == (mode in {"always", "eligible"})
    assert not wants_read("reliable", b, v, permitted, c, 7)[0]  # strict tie
    assert wants_read("reliable", b, v, permitted, c, 6)[0]
    assert update(b, .2, .8) == pytest.approx(.8)
    assert update(b, 0, 0) == b


def test_garbled_value_bound():
    rng = np.random.default_rng(8)
    b = rng.random(100)
    v = rng.normal(size=(100, 2, 3))
    for limit in (1, 2, 3):
        allowed = np.tile(np.arange(3) < limit, (100, 1))
        perfect = quote(b, v, allowed, 0)
        noisy = quote(b, v, allowed, .2)
        assert np.all(noisy <= perfect + 1e-10)
        np.testing.assert_allclose(noisy, quote(b, v, allowed, .8), atol=1e-10)
        if limit == 1:
            assert np.max(perfect) < 1e-10


def simulate(cfg, name="always"):
    pop = population(72500, 5, "reference")
    pop["settle"][:] = 1
    pop["delay"][:] = 0
    pop["consent"][:] = True
    pop["revoke"][:] = True
    trace = []
    table = np.tile([.01, .2, .9], (4, 2, len(DAYS), 1))
    data = run("reference", pop, cfg, name, np.full(4, .5), table, trace)
    check(trace, cfg, pop, data)
    return pop, trace, data


def test_calendar_window_charges_and_revocation():
    c = Condition(cap=3, timeout=1, withdraw=True)
    pop, ev, data = simulate(c)
    assert [e["action"][0] for e in ev] == [2, 2, 0, 0, 1, 0]
    assert np.all(data["binding"] == 2)
    assert data["failures"].all() and np.all(data["fees"] == 8)
    assert np.all(data["utility"] == -8-35-4*c.burden)
    ev[2]["action"][0] = 1
    with pytest.raises(ValueError, match="retry limit"):
        check(ev, c, pop, data)


def test_pending_and_cap_change():
    _, ev, data = simulate(Condition(delay=1, changing_cap=True))
    assert [e["action"][0] for e in ev] == [2, -1, 1, -1, 2, 0]
    assert np.all(data["held"] == 2)
    assert np.all(data["reminders"] == 2)


@pytest.mark.parametrize("policy", POLICIES)
def test_empty_service_and_closed_invoice(policy):
    c = Condition(missing=1, timeout=0)
    _, _, data = simulate(c, policy)
    if policy in ("availability", "reliable", "never", "retry"):
        assert not data["reads"].any()
    assert (data["reads"] == data["failures"]).all()
    pop = population(55, 10, "liquidity")
    pop["settle"][:] = 0
    ev = []
    data = run("liquidity", pop, c, policy, np.full(4, .5), np.full((4, 2, 7, 3), .5), ev)
    check(ev, c, pop, data)
    assert np.all(data["credit"] == pop["amount"])
    assert all((e["action"] == -1).all() and not e["read"].any() for e in ev[1:])


@pytest.mark.parametrize("key", list(conditions()))
def test_replay_grid(key):
    c = conditions()[key]
    for arm in POLICIES:
        simulate(c, arm)


@pytest.mark.parametrize("changes", [dict(timeout=-.1), dict(missing=1.1), dict(fee=-1),
                                     dict(burden=float("nan")), dict(calendar=(1, 1, 3))])
def test_invalid_scenario(changes):
    with pytest.raises(ValueError):
        replace(Condition(), **changes)


def test_two_action_boundary_matches_enumeration():
    rng = np.random.default_rng(703)
    b = rng.random(200)
    loss, benefit = rng.uniform(.1, 200, size=(2, 200))
    values = np.zeros((len(b), 2, 2))
    values[:, 0, 0], values[:, 1, 0] = -loss, benefit
    a, c = (1-b)*loss, b*benefit
    for error in (0, .1, .33, .5):
        exact = quote(b, values, np.ones((len(b), 2), dtype=bool), error)
        np.testing.assert_allclose(exact, np.maximum(0, np.minimum(a, c)-error*(a+c)),
                                   atol=1e-10)
