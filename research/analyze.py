"""Reconcile frozen ledgers and bootstrap paired customer differences within seeds."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from policy.limits import RETRY_ACTIONS
from research.actions import NUDGE
from research.router import POLICIES
from research.run import save, scenarios
from research.train import digest

KEY = ["seed", "customer", "cycle"]
METRICS = ["net", "settled", "reminders_sent", "retries_used", "lookup",
           "paid_reads", "failed_reads", "changed", "lookup_fee", "action_cost", "fees"]
LABELS = ["Always retry", "History rule", "Never fetch", "Always fetch", "Uncertainty",
          "Unrestricted gain", "Eligible gain"]


def aggregate(rows, scenario, safety):
    if rows.duplicated(KEY + ["policy", "step"]).any():
        raise ValueError("Duplicate decision")
    if not (rows.lookup * scenario["fee"] == rows.lookup_fee).all():
        raise ValueError("Fee mismatch")
    rows["fees"] = rows.action_cost + rows.lookup_fee
    rows["net"] = rows.credit - rows.fees
    rows["settled"] = (rows.credit > 0).astype(int)
    rows["reminders_sent"] = (rows.executed == NUDGE).astype(int)
    rows["retries_used"] = rows.executed.isin(RETRY_ACTIONS).astype(int)
    rows["paid_reads"] = (rows.lookup_fee > 0).astype(int)
    rows["failed_reads"] = rows.lookup * (rows.profile == "unavailable")
    rows["changed"] = rows.lookup * (rows.before != rows.executed)
    cycles = rows.groupby(KEY + ["policy"])[METRICS + ["blocked"]].sum()
    if cycles[["lookup", "settled"]].gt(1).any().any():
        raise ValueError("Duplicate charge or credit")
    table = cycles.groupby("policy")[METRICS].mean().loc[list(POLICIES)]
    table["invoices"] = cycles.groupby("policy").size()
    table["blocked"] = cycles.blocked.groupby("policy").sum()
    table["violations"] = [safety[p]["violations"] for p in POLICIES]
    totals = cycles.net.groupby("policy").sum()
    for p in POLICIES:
        audit = safety[p]
        if (audit["invoices"] != table.loc[p, "invoices"] or audit["total_net"] != totals[p]
                or audit["blocked"] != table.loc[p, "blocked"]
                or not np.isclose(table.loc[p, "net"] * audit["invoices"], totals[p])):
            raise ValueError(f"Failed ledger reconciliation for {p}")
    paired = cycles.net.unstack("policy")
    if paired.isna().any().any() or set(paired) != set(POLICIES):
        raise ValueError("Unmatched policy outcomes")
    return table.reset_index(), paired


def bootstrap(differences, n, seed):
    """Same customer resample for every comparator and scenario in a replicate."""
    rng = np.random.default_rng(seed)
    pooled = np.zeros((n, differences.shape[1]))
    intervals = []

    def summarize(label, frame, sums):
        lo, hi = np.percentile(sums / len(frame), [2.5, 97.5], axis=0)
        intervals.append(pd.DataFrame(dict(seed=label, invoices=len(frame),
                                           difference=frame.mean(), lower=lo, upper=hi)))

    for label, frame in differences.groupby(level="seed"):
        if frame.index.get_level_values("customer").has_duplicates:
            raise ValueError("Expected one invoice per customer within seed")
        size = len(frame)
        counts = rng.multinomial(size, np.full(size, 1 / size), size=n)
        sums = counts @ frame.to_numpy()
        summarize(label, frame, sums)
        pooled += sums
    summarize("all", differences, pooled)
    return pd.concat(intervals).reset_index()


def traces(rows, out):
    proposed = rows[rows.policy == "proposed"]
    for name, mask in [("changed", proposed.changed == 1),
                       ("skipped", (proposed.lookup == 0) & proposed.gain.notna())]:
        cases = proposed[mask]
        if cases.empty:
            (out / f"{name}.txt").write_text("No qualifying decision observed.\n")
        else:
            customer = cases.customer.iloc[0]
            rows[rows.customer == customer].to_csv(out / f"{name}.csv", index=False)


def figures(table, intervals, primary, config, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False,
                         "axes.edgecolor": "#b1bac7", "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True, layout="constrained")
    overall = intervals[(intervals.seed == "all") & (intervals.run != "outage")]
    for cap, ax in zip(config["caps"], axes, strict=True):
        ax.axhline(0, color="#667788", linewidth=1)
        for rival, color, marker in [("uncertainty", "#096b77", "o"),
                                     ("unrestricted", "#b24b23", "s")]:
            points = overall[(overall.comparator == rival) & (overall.cap == cap)].sort_values("fee")
            ax.plot(points.fee, points.difference, marker=marker, color=color,
                    label="vs " + rival, linewidth=2)
        ax.set(xticks=config["fees"], xlabel="Lookup fee (INR)",
               title=f"Reminder cap of {cap}")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Eligible gain minus comparator (INR / invoice)")
    axes[-1].legend(frameon=False)
    fig.savefig(out / "value.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, sharex=True,
                             layout="constrained")
    y = np.arange(len(POLICIES))
    for name, ax in zip([primary, "outage"], axes, strict=True):
        data = table[table.run == name].set_index("policy").loc[list(POLICIES)]
        ax.barh(y - .17, data.paid_reads, height=.32, color="#096b77", label="Paid reads")
        ax.barh(y + .17, data.reminders_sent, height=.32, color="#dc8d39", label="Reminders")
        ax.set(yticks=y, yticklabels=LABELS, xlim=(0, 1), xlabel="Mean per initial invoice",
               title="Available history" if name == primary else "20% outage probability")
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="outside lower center", frameon=False)
    fig.savefig(out / "burden.png", dpi=160)
    plt.close(fig)


def analyze(path, n, out):
    manifest = json.loads((path / "manifest.json").read_text())
    config = manifest["config"]
    safety = json.loads((path / "safety.json").read_text())
    out.mkdir(parents=True, exist_ok=False)
    tables, diffs = [], {}
    design = dict(scenarios(config))
    primary = next(k for k, v in design.items() if v == config["primary"])
    for name, scenario in design.items():
        ledger = path / (name + ".csv.gz")
        if digest(ledger) != safety[name]["sha256"]:
            raise ValueError(f"Ledger changed: {ledger}")
        rows = pd.read_csv(ledger)
        table, paired = aggregate(rows, scenario, safety[name])
        tables.append(table.assign(run=name, **scenario))
        for rival in POLICIES:
            if rival != "proposed":
                diffs[name, rival] = paired.proposed - paired[rival]
        if name == primary:
            traces(rows, out)
    differences = pd.DataFrame(diffs)
    if differences.isna().any().any():
        raise ValueError("Unmatched scenarios")
    differences.columns.names = ["run", "comparator"]
    intervals = bootstrap(differences, n, config["bootstrap_seed"])
    intervals = intervals.join(pd.DataFrame(design).T, on="run")
    table = pd.concat(tables)
    table.to_csv(out / "policies.csv", index=False)
    table[table.run == primary].to_csv(out / "primary.csv", index=False)
    intervals.to_csv(out / "intervals.csv", index=False)
    save(out / "analysis.json", dict(resamples=n, seed=config["bootstrap_seed"],
                                      method="paired percentile within seed", primary=primary))
    figures(table, intervals, primary, config, out)
    print(intervals[(intervals.run == primary) & (intervals.comparator == "uncertainty")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    analyze(args.input, args.bootstrap, args.output or args.input / "analysis")
