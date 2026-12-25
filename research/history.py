"""Synthetic dated events. Day zero starts the evaluated invoice."""
from dataclasses import dataclass
from random import Random

import numpy as np

from research.actions import NUDGE, State, eligible
from research.environment import Decision, Environment, Invoice
from simulator.config import FAILURE_REASON_WEIGHTS, PLAN_AMOUNTS, PLAN_AMOUNT_WEIGHTS
from simulator.customer_generator import generate_customers

PROFILES = ("high", "low", "none")


@dataclass(frozen=True)
class Event:
    customer: str
    day: int
    action: str
    propensity: float
    paid: int


def history(events, customer, cutoff=0):
    results = [e.paid for e in events if e.customer == customer
               and e.day < cutoff and e.action == NUDGE]
    if not results:
        return "none"
    return "high" if 2 * sum(results) >= len(results) else "low"


def randomized(invoice):
    rng = Random(f"{invoice.customer}/{invoice.cycle}/assignment")
    env = Environment(invoice, "randomized", "uniform")
    while choices := eligible(env.state):
        s = env.state
        action = rng.choice(choices)
        row = env.step(s.step, Decision(action, "randomized"))
        event = Event(invoice.customer, invoice.cycle * 30 + row["day"],
                      row["executed"], 1 / len(choices), int(row["credit"] > 0))
        yield s, event


def population(config, split):
    seeds = config["seeds"]
    all_seeds = [s for group in seeds.values() for s in group]
    if (len(set(all_seeds)) != len(all_seeds)
            or set(all_seeds) & {777, 555, 101, 202, 303}):
        raise ValueError("Seeds must be disjoint and exclude historical evaluations")
    for seed in seeds[split]:
        customers = generate_customers(config["customers"], np.random.default_rng(seed), seed)
        for record in customers.to_dict("records"):
            customer = f"{seed}-{record['customer_id']}"
            rng = Random(customer)
            amount = rng.choices(PLAN_AMOUNTS, PLAN_AMOUNT_WEIGHTS)[0]
            consent = rng.random() < .9
            periods = rng.randint(0, 6)
            events = []
            settled = streak = 0
            for cycle in range(-periods, 1):
                reason = rng.choices(list(FAILURE_REASON_WEIGHTS),
                                     list(FAILURE_REASON_WEIGHTS.values()))[0].value
                initial = State(amount, record["payment_method"], reason,
                                periods + cycle, settled, streak, consent, 2,
                                "failed", 0, 0, 0, 0)
                invoice = Invoice(seed, customer, cycle, initial,
                                  record["_hidden_intrinsic_recovery_prob"],
                                  record["_hidden_retry_responsiveness"],
                                  record["_hidden_nudge_responsiveness"])
                if cycle == 0:
                    yield invoice, tuple(events)
                    break
                for _, event in randomized(invoice):
                    events.append(event)
                settled += events[-1].paid
                streak = 0 if events[-1].paid else streak + 1
