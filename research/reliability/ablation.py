"""Exploratory 2x2 decomposition added after inspecting the main results."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from .audit import check
from .fit import WORLDS
from .policy import Condition
from .simulate import population, run


def decompose(root):
    rows = []
    recorded = pd.read_csv(root/"replicates.csv").query(
        "model == 'ensemble' and scenario == 'main'"
    ).set_index(["rep", "world", "policy"])
    for rep, fit in enumerate(json.loads((root/"fits.json").read_text())):
        for i, world in enumerate(WORLDS):
            pop = population(fit["seed"]+3+i, 2000, world)
            for name in ("eligible", "reliable"):
                for decode in (False, True):
                    trace = []
                    data = run(world, pop, Condition(), name, np.array(fit["prior"]),
                               np.array(fit["forecasts"]["ensemble"]), trace, decode_noise=decode)
                    check(trace, Condition(), pop, data)
                    u = data["utility"].mean()
                    if decode == (name == "reliable"):
                        np.testing.assert_allclose(u, recorded.loc[(rep, world, name), "utility"],
                                                   atol=1e-8, rtol=0)
                    rows.append(dict(rep=rep, world=world, price=name, decode=decode,
                                     utility=u, reads=data["reads"].mean()))
    df = pd.DataFrame(rows)
    df.to_csv(root/"factorial.csv", index=False, float_format="%.10f")
    w = df.pivot(index=["world", "rep"], columns=["price", "decode"], values="utility")
    a, b = w["eligible", False], w["eligible", True]
    c, d = w["reliable", False], w["reliable", True]
    contrasts = pd.DataFrame(dict(price_only=c-a, decode_only=b-a, price_given_decode=d-b,
                                  decode_given_price=d-c, interaction=d-c-b+a))
    g = contrasts.groupby("world")
    band = g.sem()*t.ppf(.975, 11)
    out = pd.concat(dict(gain=g.mean().stack(), lower=(g.mean()-band).stack(),
                         upper=(g.mean()+band).stack()), axis=1)
    out.index.names = ["world", "contrast"]
    out.to_csv(root/"decomposition.csv", float_format="%.10f")
    print(out.round(3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    decompose(parser.parse_args().root)
