"""Rebuild every trajectory from the archived fits and check event accounting."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from policy.limits import (INTERVENTION_WINDOW_DAYS, MAX_INTERVENTIONS_PER_WINDOW,
                           MAX_RETRIES_PER_BILLING_CYCLE)
from .benchmark import KEY, summarize
from .fit import WORLDS, DAYS
from .policy import COST, POLICIES, conditions
from .simulate import population, run


def check(events, cfg, pop, data):
    def reject(bad, reason):
        if np.any(bad):
            raise ValueError(reason)

    n = len(pop["x"])
    settled, read = np.zeros((2, n), dtype=bool)
    reminders, retries, pending = np.zeros((3, n), dtype=int)
    expense, fees = np.zeros((2, n))
    prior = []
    for event, day in zip(events, cfg.calendar, strict=True):
        a, buy, pay = (event[k] for k in ("action", "read", "settles"))
        ready = ~settled & (pending <= day)
        reject((event["day"] != day) | (ready != event["ready"]) |
               (event["pending"] != (pending > day)), "state")
        reject((a < -1) | (a > 2) | ((a == -1) == ready), "execution")
        reject(pay & ~ready, "duplicate or premature settlement")
        reject(buy & (read | ~ready), "invalid lookup")
        fee = (2 if day >= 3 else 30) if cfg.dynamic_fee else cfg.fee
        reject(event["fee"] != fee*buy, "lookup charge")
        active = a >= 1
        recent = sum(mask for t, mask in prior if t > day - INTERVENTION_WINDOW_DAYS)
        reject(active & ((recent >= MAX_INTERVENTIONS_PER_WINDOW) |
                         (retries >= MAX_RETRIES_PER_BILLING_CYCLE)), "retry limit")
        cap = cfg.cap
        if cfg.changing_cap and day > 0:
            cap = 2 if day >= 5 else 0
        revoked = pop["revoke"] if cfg.withdraw and day >= 3 else False
        reject((a == 2) & (~pop["consent"] | revoked | (reminders >= cap)), "contact")
        delayed = active & (pop["delay"][DAYS.index(day)] < cfg.delay)
        reject(event["delayed"] != delayed, "confirmation")
        pending[delayed] = day + 3
        prior.append((day, active))
        settled |= pay
        read |= buy
        retries += active
        reminders += a == 2
        fees += event["fee"]
        expense += COST[1]*active + (COST[2]-COST[1])*(a == 2)
    credit = settled*pop["amount"]
    net = credit-expense-fees
    utility = net - cfg.burden*reminders**2 - cfg.churn_loss*(1-.97**reminders)
    for k, v in dict(credit=credit, net=net, actions=expense, fees=fees, paid=settled,
                     utility=utility, retries=retries, reminders=reminders, reads=read).items():
        reject(~np.isclose(v, data[k], rtol=0, atol=1e-8), k)


def audit(root):
    df = pd.read_csv(root/"replicates.csv")
    index = KEY + ["rep", "policy"]
    recorded = df.set_index(index, verify_integrity=True)
    count = 0
    fits = json.loads((root/"fits.json").read_text())
    if [r["seed"] for r in fits] != list(range(71000, 71120, 10)):
        raise ValueError("Refit seeds")
    for rep, fit in enumerate(fits):
        prior = np.array(fit["prior"])
        for i, world in enumerate(WORLDS):
            pop = population(fit["seed"]+3+i, 2000, world)
            for name, cfg in conditions().items():
                for model in (["catboost", "lightgbm", "logistic", "ensemble"]
                              if name == "main" else ["ensemble"]):
                    table = np.array(fit["forecasts"][model])
                    for arm in POLICIES:
                        trace = []
                        data = run(world, pop, cfg, arm, prior, table, trace)
                        check(trace, cfg, pop, data)
                        expected = recorded.loc[(world, name, model, rep, arm)]
                        actual = [data[k].mean() for k in expected.index]
                        np.testing.assert_allclose(expected.values, actual, atol=1e-8, rtol=0)
                        count += 1
        print(f"Audited refit {rep+1}", flush=True)
    if count != len(df):
        raise ValueError("Unexpected grid size")
    scores = pd.read_csv(root/"scores.csv")
    for key, computed in dict(paired=summarize(df),
                              means=df.drop(columns="rep").groupby(KEY+["policy"]).mean().reset_index(),
                              predictions=scores.drop(columns="rep").groupby("model").mean().reset_index()).items():
        pd.testing.assert_frame_equal(computed, pd.read_csv(root/f"{key}.csv"),
                                      check_exact=False, atol=1e-8, rtol=0)
    print(f"Passed {count} policy cells, {count*2000:,} invoice trajectories")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    audit(parser.parse_args().root)
