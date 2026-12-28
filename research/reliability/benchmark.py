"""Reproduce the prespecified evaluation and paired inference."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from .fit import WORLDS, train
from .policy import POLICIES, conditions
from .simulate import population, run

KEY = ["world", "scenario", "model"]


def summarize(frame):
    wide = frame.pivot(index=KEY+["rep"], columns="policy", values="utility")
    if not wide.notna().all().all() or set(wide.columns) != set(POLICIES):
        raise ValueError("Missing paired arm")
    if not (wide.groupby(KEY).size() == 12).all():
        raise ValueError("Missing replicate")
    delta = wide.rsub(wide["reliable"], axis=0).drop(columns="reliable")
    grouped = delta.groupby(KEY)
    band = grouped.sem()*t.ppf(.975, 11)
    avg = grouped.mean()
    return pd.concat({k: v.stack() for k, v in dict(
        gain=avg, lower=avg-band, upper=avg+band, wins=delta.gt(0).groupby(KEY).sum()
    ).items()}, axis=1).reset_index()


def study(out):
    out.mkdir(parents=True, exist_ok=False)
    records, forecasts, fits = [], [], []
    for rep in range(12):
        seed = 71000 + 10*rep
        prior, tables, scores = train(seed)
        fits.append(dict(seed=seed, prior=prior.tolist(),
                         forecasts={k: v.tolist() for k, v in tables.items()}))
        for model, metrics in scores.items():
            forecasts.append(dict(rep=rep, model=model, **metrics))
        for i, world in enumerate(WORLDS):
            pop = population(seed+3+i, 2000, world)
            for label, cfg in conditions().items():
                for model, table in tables.items():
                    if model != "ensemble" and label != "main":
                        continue
                    for policy in POLICIES:
                        data = run(world, pop, cfg, policy, prior, table)
                        records.append(dict(rep=rep, world=world, scenario=label, model=model,
                                            policy=policy, **{k: v.mean() for k, v in data.items()}))
        print(f"Completed independent refit {rep+1}/12", flush=True)
    df = pd.DataFrame(records)
    metrics = pd.DataFrame(forecasts)
    for key, data in dict(replicates=df, scores=metrics, paired=summarize(df),
                          predictions=metrics.drop(columns="rep").groupby("model").mean().reset_index(),
                          means=df.drop(columns="rep").groupby(KEY+["policy"]).mean().reset_index()).items():
        data.to_csv(out/f"{key}.csv", index=False, float_format="%.10f")
    (out/"fits.json").write_text(json.dumps(fits, indent=1)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    study(parser.parse_args().output)
