"""Vectorized closed-loop evaluation using identical exogenous draws in every arm."""
from dataclasses import replace

import numpy as np
from policy.limits import INTERVENTION_WINDOW_DAYS
from .fit import DAYS, HIGH, WORLDS, law
from .policy import COST, choose, churn, mask, update, wants_read


def population(seed, n, world):
    rng = np.random.default_rng(seed)
    weights = ((.25, .25, .25, .25), (.5, .3, .15, .05), (.1, .2, .3, .4))
    x = rng.choice(4, n, p=weights[WORLDS.index(world)])
    return dict(x=x, amount=rng.choice([499, 999, 1999, 4999], n),
                high=(rng.random(n) < HIGH[x]).astype(int), consent=rng.random(n) < .9,
                revoke=rng.random(n) < .5, answer=rng.random((3, n)),
                settle=rng.random((len(DAYS), n)), delay=rng.random((len(DAYS), n)))


def run(world, pop, cfg, name, prior, table, trace=None, *, decode_noise=None,
        assumed_flip=None):
    """The optional belief override leaves the physical observation process intact."""
    forecast = cfg if assumed_flip is None else replace(cfg, flip=assumed_flip)
    x, amount, high = (pop[k] for k in ("x", "amount", "high"))
    b = prior[x].copy()
    n = len(b)
    rows = np.arange(n)
    paid, used, failed, stale = np.zeros((4, n), dtype=bool)
    contacts, attempts, pending_until, held, binding = np.zeros((5, n), dtype=int)
    signal = np.full(n, -1)
    fees, expense = np.zeros((2, n))
    history = []
    timeout, absent, corrupt = pop["answer"]
    for day in cfg.calendar:
        j = DAYS.index(day)
        # Previously successful payments never re-enter, even while confirmation is outstanding.
        pending = day < pending_until
        held += pending
        ready = ~paid & ~pending
        recent = sum((active for t, active in history if day-t < INTERVENTION_WINDOW_DAYS),
                     start=np.zeros(n, dtype=int))
        consent = pop["consent"] & ~(pop["revoke"] & (cfg.withdraw and day >= 3))
        cap = (0 if 1 <= day < 5 else 2 if day >= 5 else 1) if cfg.changing_cap else cfg.cap
        fee = (30 if day < 3 else 2) if cfg.dynamic_fee else cfg.fee
        allowed = mask(ready, consent, cap, contacts, attempts, recent)
        binding += ready & ~allowed[:, 1] & mask(ready, consent, cap, contacts, attempts, 0)[:, 1]
        pred = table[x, :, j, :]
        value = pred * amount[:, None, None] - COST
        value[:, :, 2] -= (cfg.burden*(2*contacts+1) + cfg.churn_loss*(
            churn(contacts+1)-churn(contacts)))[:, None]
        buy = ready & ~used & wants_read(name, b, value, allowed, forecast, fee)
        fees += fee*buy
        used |= buy
        unavailable = (timeout < cfg.timeout) | (absent < cfg.missing)
        failed |= buy & unavailable
        success = buy & ~unavailable
        stale |= success & (corrupt < cfg.flip)
        signal[success] = high[success] ^ stale[success]
        decode = name == "reliable" if decode_noise is None else decode_noise
        error = forecast.flip if decode else 0
        like_high = np.where(signal == 1, 1-error, error)
        b = np.where(success, update(b, 1-like_high, like_high), b)
        a = choose(name, b, value, allowed, signal)
        if not allowed[rows, a].all():
            raise ValueError("Unauthorized action")
        active = a > 0
        history.append((day, active))
        probability = law(world, x, high, day, a, contacts)
        settles = ready & (pop["settle"][j] < probability)
        delayed = active & (pop["delay"][j] < cfg.delay)
        pending_until[delayed] = day + 3
        if trace is not None:
            trace.append(dict(day=day, ready=ready, pending=pending, consent=consent, cap=cap,
                              action=np.where(ready, a, -1), read=buy, fee=fee*buy,
                              settles=settles, delayed=delayed, binding=binding.copy()))
        paid |= settles
        attempts += active
        contacts += a == 2
        expense += COST[a]
        likelihood = 1-pred[rows, :, a]
        b = np.where(ready & ~settles, update(b, likelihood[:, 0], likelihood[:, 1]), b)
    credit = amount*paid
    net = credit-expense-fees
    return dict(utility=net-cfg.burden*contacts**2-cfg.churn_loss*churn(contacts),
                net=net, credit=credit, paid=paid, actions=expense, fees=fees, reads=used,
                failures=failed, errors=stale, reminders=contacts, retries=attempts,
                burden=contacts**2, churn_risk=churn(contacts), held=held, binding=binding)
