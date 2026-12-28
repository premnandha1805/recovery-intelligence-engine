"""Post hoc check of wrong signal error assumptions, holding true error at 20%."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from .audit import check
from .policy import Condition
from .simulate import population, run


def sensitivity(root):
    fits = json.loads((root/"fits.json").read_text())
    data = pd.read_csv(root/"replicates.csv").query(
        "world == 'reference' and model == 'ensemble' and scenario == 'main'"
    ).pivot(index="rep", columns="policy", values="utility")
    rows = []
    for rep, fit in enumerate(fits):
        pop = population(fit["seed"]+3, 2000, "reference")
        for error in [0, .1, .2, .3, .4, .5]:
            trace = []
            result = run("reference", pop, Condition(), "reliable", np.array(fit["prior"]),
                         np.array(fit["forecasts"]["ensemble"]), trace, assumed_flip=error)
            check(trace, Condition(), pop, result)
            utility = result["utility"].mean()
            controls = {0: "availability", .2: "reliable", .5: "never"}
            if error in controls:
                np.testing.assert_allclose(utility, data.loc[rep, controls[error]], atol=1e-8, rtol=0)
            rows.append(dict(rep=rep, assumed=error, reads=result["reads"].mean(),
                             utility=utility, gain=utility-data.loc[rep, "eligible"]))
    frame = pd.DataFrame(rows)
    frame.to_csv(root/"assumptions.csv", index=False, float_format="%.10f")
    by_error = frame.groupby("assumed")
    avg = by_error[["reads", "utility", "gain"]].mean()
    band = by_error.gain.sem()*t.ppf(.975, 11)
    avg["lower"], avg["upper"] = avg.gain-band, avg.gain+band
    avg.to_csv(root/"sensitivity.csv", float_format="%.10f")
    print(avg.round(3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    sensitivity(parser.parse_args().root)
