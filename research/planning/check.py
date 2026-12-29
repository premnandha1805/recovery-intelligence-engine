"""Compare a fresh replay with published tables and independently check the contrasts."""
import argparse
from pathlib import Path
from statistics import mean, stdev
from math import sqrt
import numpy as np
import pandas as pd


def check(root):
    published = Path("results/planning")
    for file in sorted(published.rglob("*.csv")):
        relative = file.relative_to(published)
        expected = pd.read_csv(file)
        actual = pd.read_csv(root / relative)
        pd.testing.assert_frame_equal(expected, actual, check_exact=False, atol=1e-8, rtol=0)
        print(f"{relative}: {len(actual)} rows")
    frame = pd.read_csv(root / "replicates.csv").set_index(["period", "world", "policy", "rep"])
    if not frame.index.is_unique:
        raise ValueError("Duplicate policy row")
    contrasts = pd.read_csv(root / "paired.csv")
    for r in contrasts.itertuples():
        values = [frame.at[(r.period, r.world, r.left, k), r.metric] -
                  frame.at[(r.period, r.world, r.right, k), r.metric] for k in range(12)]
        center = mean(values)
        margin = 2.200985160082949 * stdev(values)/sqrt(12)
        np.testing.assert_allclose([r.mean, r.lower, r.upper],
                                   [center, center-margin, center+margin], rtol=0, atol=1e-8)
    scores = pd.read_csv(root / "scores.csv")
    wide = scores.pivot(index="rep", columns="model", values="brier")
    reduction = wide.constant - wide.ensemble
    radius = 2.200985160082949 * stdev(reduction)/sqrt(12)
    print(f"Brier reduction {mean(reduction):.6f} +/- {radius:.6f}")
    print(f"Checked {len(contrasts)} paired comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    check(parser.parse_args().root)

