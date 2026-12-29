"""A standalone balance and top-up process. No learned settlement probabilities."""
import numpy as np


def generate(seed, n):
    # All financial quantities are in units of the invoice. A shortfall at
    # initiation is followed by two possible credits and persistent top-ups.
    rng = np.random.default_rng(seed)
    x = rng.choice(4, n, p=[.35, .15, .15, .35])
    amount = rng.choice([499, 999, 1999, 4999], n)
    high = (rng.random(n) < (.20+.20*x)).astype(int)
    return dict(x=x, amount=amount, high=high, consent=rng.random(n) < .9,
                answer=rng.random((3, n)), opening=rng.uniform(.05, .95, n),
                payday=rng.integers(1, 19, n), credit=rng.uniform(.35, 1.25, n),
                extra=rng.uniform(0, .4, n), topup=rng.random(n),
                channel=rng.random((15, n)))


def settle(pop, day, action, topped_up):
    """Apply a reminder-triggered transfer before trying collection."""
    transfer = (action == 2) & (pop["topup"] < .08 + .36*pop["high"])
    topped_up = topped_up | transfer
    balance = (pop["opening"] + pop["credit"]*(pop["payday"] <= day)
               + pop["extra"]*(day >= 7) + .65*topped_up)
    success = (balance >= 1) & (pop["channel"][day] < np.where(action > 0, .88, .12))
    return success, topped_up

