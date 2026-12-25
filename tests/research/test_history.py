from dataclasses import replace

import pytest

from research.actions import NUDGE, RETRY
from research.history import Event, history, population
from research.train import FEATURES, features, records

CONFIG = {"customers": 12, "seeds": {"train": [1101], "dev": [1201], "test": [1301]}}


def test_time_and_customer_boundary():
    events = [Event("A", -3, RETRY, .5, 1), Event("A", 0, NUDGE, .5, 1),
              Event("A", 1, NUDGE, .5, 1), Event("B", -1, NUDGE, .5, 1)]
    assert history(events, "A") == "none"
    events.append(Event("A", -2, NUDGE, .5, 0))
    assert history(events, "A") == "low"
    events.append(Event("A", -1, NUDGE, .5, 1))
    assert history(events, "A") == "high"


def test_private_fields_and_future_events():
    inv, events = next(population(CONFIG, "train"))
    changed = replace(inv, natural=1, nudge_response=-1)
    future = Event(inv.customer, 7, NUDGE, .5, 1)
    assert features(changed.initial) == features(inv.initial)
    assert history(events + (future,), inv.customer) == history(events, inv.customer)
    assert set(FEATURES) == {"amount", "step", "retries", "recent", "reminders",
                             "periods", "settled_before", "streak", "method", "reason"}


def test_splits_and_propensities():
    ids = set()
    for split in CONFIG["seeds"]:
        for inv, events in population(CONFIG, split):
            assert inv.customer not in ids
            ids.add(inv.customer)
            assert all(e.day < 0 and e.customer == inv.customer and
                       e.propensity in {1/3, .5, 1} for e in events)
    with pytest.raises(ValueError):
        records(CONFIG, "test")
    with pytest.raises(ValueError):
        list(population(dict(CONFIG, seeds={"train": [1], "test": [1]}), "train"))
