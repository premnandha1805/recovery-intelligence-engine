"""Regenerate lookup counts and action switches from the six original test ledgers."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def aggregate(ledgers, data, output):
    audit = json.loads((data / "audit.json").read_text())
    frames = []
    for seed in audit["seeds"]:
        path = ledgers / f"{seed['seed']}.csv.gz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != seed["sha256"]:
            raise ValueError(f"{path} differs from the archived test ledger")
        rows = pd.read_csv(path, usecols=["run", "policy", "day", "lookup", "before", "executed"])
        if len(rows) != seed["decisions"]:
            raise ValueError(f"Unexpected row count in {path}")
        frames.append(rows.loc[rows.lookup == 1].copy())
    reads = pd.concat(frames, ignore_index=True)
    reads["switch"] = reads.before != reads.executed
    times = reads.groupby(["run", "policy", "day"]).agg(
        reads=("lookup", "sum"), switched=("switch", "sum")
    )
    changes = reads.groupby(["run", "policy", "before", "executed"]).size()
    times.to_csv(output / "timing.csv")
    changes.rename("reads").to_csv(output / "switches.csv")
    print(f"Verified {len(frames)} test ledgers and grouped {len(reads):,} lookups.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledgers", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    data = root / "data" if (root / "data").is_dir() else root.parent / "results/followup"
    aggregate(args.ledgers, data, data if (root / "data").is_dir() else root)
