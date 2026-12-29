"""Run the prespecified follow-up on archived forecasts and fresh streams."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from research.reliability.fit import DAYS, WORLDS, law, sample
from research.reliability.simulate import population, run
from .balance import generate
from .planner import CFG, solve, UNUSED, EMPTY
from .replay import replay, FIXED, FALLBACK, Monitor

ARCHIVE = Path("results/reliability")
METRICS = ["utility", "net", "paid", "reads", "reminders", "retries"]
PAIRS = [("plan", "reliable"), ("plan", "plan_never"), ("plan_never", "never"),
         ("plan", "retry"), ("reliable", "eligible"), ("reliable", "never"),
         ("adaptive", "reliable"), ("adaptive_retry", "reliable"),
         ("adaptive", "never"), ("adaptive_retry", "retry")]


def scores(seed, table):
    _, train = sample(seed, 18000)
    features, y = sample(seed+2, 6000)
    x, h, day, action = features.T
    pred = table[x, h, np.searchsorted(DAYS, day), action]
    truth = law("reference", x, h, day, action)
    for model, f in [("constant", np.full(len(y), train.mean())),
                     ("ensemble", pred), ("law", truth)]:
        positive = f >= .5
        yield dict(model=model, prevalence=y.mean(), accuracy=(positive == y).mean(),
                   expected_accuracy=np.where(positive, truth, 1-truth).mean(),
                   sensitivity=positive[y == 1].mean(), specificity=(~positive[y == 0]).mean(),
                   brier=np.mean((f-y)**2), tp=int(positive[y == 1].sum()),
                   fp=int(positive[y == 0].sum()), positives=int(y.sum()))


def summary(data):
    return {k: data[k].mean() for k in METRICS}


def paired(frame):
    for (period, world), block in frame.groupby(["period", "world"]):
        for metric in METRICS:
            wide = block.pivot(index="rep", columns="policy", values=metric)
            if len(wide) != 12 or wide.isna().any().any():
                raise ValueError("Incomplete refits")
            for left, right in PAIRS:
                if period == "original" and left in FALLBACK:
                    continue
                d = wide[left]-wide[right]
                half = d.sem()*t.ppf(.975, 11)
                yield dict(period=period, world=world, metric=metric, left=left, right=right,
                           mean=d.mean(), lower=d.mean()-half, upper=d.mean()+half,
                           wins=(d > 0).sum())


def evaluate(out):
    out.mkdir(parents=True, exist_ok=False)
    archive = json.loads((ARCHIVE/"fits.json").read_text())
    if len(archive) != 12:
        raise ValueError("Expected 12 fits")
    old, streams, forecasts, alarms = [], [], [], []
    for rep, fit in enumerate(archive):
        seed = fit["seed"]
        prior = np.asarray(fit["prior"])
        table = np.asarray(fit["forecasts"]["ensemble"])
        plan = solve(prior, table)
        if np.any(plan.initial[:, UNUSED] < plan.initial[:, EMPTY]-1e-7):
            raise AssertionError("Information option cannot lower fitted root value")
        forecasts.extend(dict(rep=rep, **r) for r in scores(seed, table))
        for i, world in enumerate(WORLDS):
            pop = population(seed+3+i, 2000, world)
            for name in FIXED:
                data, _ = replay(world, pop, name, prior, table, plan)
                if not name.startswith("plan"):
                    original = run(world, pop, CFG, name, prior, table)
                    for key in METRICS:
                        np.testing.assert_array_equal(data[key], original[key])
                old.append(dict(rep=rep, world=world, policy=name, **summary(data)))
        for i, target in enumerate((*WORLDS, "balance")):
            monitor = Monitor()
            for batch in range(1, 9):
                world = "reference" if batch <= 2 else target
                draw = 810000 + 1000*rep + 100*i + batch
                pop = generate(draw, 2000) if world == "balance" else population(draw, 2000, world)
                # Each adaptive policy selects its arm BEFORE this batch is observed.
                choices = {k: monitor.select(v) for k, v in FALLBACK.items()}
                values = {}
                for name in FIXED:
                    data, feedback = replay(world, pop, name, prior, table, plan)
                    values[name] = summary(data)
                    if name == "reliable":
                        observed = feedback
                for policy, arm in {**dict(zip(FIXED, FIXED)), **choices}.items():
                    streams.append(dict(rep=rep, world=target, batch=batch, policy=policy,
                                        selected=arm, **values[arm]))
                # The two adaptive arms share the same observed history until alarm.
                # No post-alarm outcome from a shadow arm can enter the monitor.
                if not monitor.alarm:
                    score = monitor.observe(batch, *observed)
                    alarms.append(dict(rep=rep, world=target, batch=batch, score=score,
                                       alarm=monitor.alarm))
        print(f"Replayed fit {rep+1}/12", flush=True)
    batches = pd.DataFrame(streams)
    keys = ["world", "rep", "policy"]
    parts = [pd.DataFrame(old).assign(period="original")]
    for period, start in [("stream", 1), ("post", 3)]:
        parts.append(batches[batches.batch >= start].groupby(keys)[METRICS].mean()
                     .reset_index().assign(period=period))
    frame = pd.concat(parts, ignore_index=True)
    pred = pd.DataFrame(forecasts)
    for key, data in dict(replicates=frame, batches=batches, alarms=pd.DataFrame(alarms),
                          scores=pred, paired=pd.DataFrame(paired(frame)),
                          means=frame.groupby(["period", "world", "policy"])[METRICS].mean().reset_index(),
                          prediction=pred.groupby("model")[list(pred.columns[2:8])].mean().reset_index()).items():
        data.to_csv(out/f"{key}.csv", index=False, float_format="%.10f", lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    evaluate(parser.parse_args().output)

