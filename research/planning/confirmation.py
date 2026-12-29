"""Post-hoc sensitivity: require repeated alarms on fresh draws, with frozen fits."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from research.reliability.fit import WORLDS
from research.reliability.simulate import population
from .balance import generate
from .replay import Monitor, replay
from .study import ARCHIVE


def evaluate(out):
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for rep, fit in enumerate(json.loads((ARCHIVE/"fits.json").read_text())):
        prior = np.array(fit["prior"])
        table = np.array(fit["forecasts"]["ensemble"])
        for i, target in enumerate((*WORLDS, "balance")):
            monitors = [Monitor(required=k) for k in (1, 2)]
            for batch in range(1, 9):
                world = "reference" if batch <= 2 else target
                seed = 910000+1000*rep+100*i+batch
                pop = generate(seed, 2000) if world == "balance" else population(seed, 2000, world)
                choices = [m.select("never") for m in monitors]
                static, observed = replay(world, pop, "reliable", prior, table)
                blind, _ = replay(world, pop, "never", prior, table)
                for monitor, choice in zip(monitors, choices):
                    values = static if choice == "reliable" else blind
                    if not monitor.alarm:
                        monitor.observe(batch, *observed)
                    rows.append(dict(rep=rep, world=target, batch=batch, required=monitor.required,
                                     selected=choice, alarm=monitor.alarm, reads=values["reads"].mean(),
                                     utility=values["utility"].mean(),
                                     gain=(values["utility"]-static["utility"]).mean()))
    df = pd.DataFrame(rows)
    df.to_csv(out/"events.csv", index=False, float_format="%.10f", lineterminator="\n")
    summary = []
    for (world, required), g in df.groupby(["world", "required"]):
        change = g.groupby("rep").gain.mean()
        alarm = g.groupby("rep").alarm.max()
        band = change.sem()*t.ppf(.975, len(change)-1)
        summary.append(dict(world=world, required=required, alarms=(alarm > 0).sum(),
                            early=alarm.isin([1, 2]).sum(), gain=change.mean(),
                            lower=change.mean()-band, upper=change.mean()+band))
    pd.DataFrame(summary).to_csv(out/"summary.csv", index=False, float_format="%.10f",
                                 lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    evaluate(parser.parse_args().output)

