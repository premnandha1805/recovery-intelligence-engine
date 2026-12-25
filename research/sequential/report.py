"""Verify the ledger independently, aggregate complete invoices, then resample pairs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.analyze import bootstrap
from research.run import save
from research.sequential.benchmark import POLICIES
from research.train import digest

PAIR = ["seed", "customer", "cycle"]
GROUP = PAIR + ["run", "policy"]
METRICS = ["net", "paid", "lookup", "late", "failed_read", "changed", "nudges", "attempts",
           "lookup_fee", "action_cost", "credit", "blocked"]


def require(ok, message):
    if not np.all(ok):
        raise ValueError(message)


def audit(df, seed, config):
    """Independent checks use locked pilot constants, not the planner's allowed list."""
    scenarios = config["scenarios"]
    require((df.seed == seed) & (df.cycle == 0) & (df.status == "failed"), "Wrong initial state")
    require(df.run.isin(scenarios) & df.policy.isin(POLICIES), "Unknown arm")
    require(df.cap == df.run.map({k:v["cap"] for k,v in scenarios.items()}), "Cap mismatch")
    require(df.lookup.isin([0, 1]) & (df.lookup_fee == df.lookup * df.run.map(
        {k:v["fee"] for k,v in scenarios.items()})), "Fee mismatch")
    require(df.action_cost == df.executed.map({"RETRY":5, "RETRY_NUDGE":15, "WAIT":0, "STOP":0}),
            "Action cost")
    require(df.blocked == (df.executed != df.proposed), "Proposal mismatch")
    groups = df.groupby(GROUP, sort=False)
    require(groups.cumcount() == df.step, "Step gap or duplicate")
    require((df.step == df.version) & (df.day == df.step.map({0:0,1:2,2:7,3:14})), "Wrong day")
    require((groups.cumcount(ascending=False) == 0) == (df.result != "failed"), "Terminal state")
    require(df.result.isin(["failed", "paid", "expired", "stopped"]), "Bad result")
    require((df.result != "expired") | (df.step == 3), "Early expiry")
    require((df.result == "stopped") == (df.executed == "STOP"), "Stop mismatch")
    require((df.streak >= 3) == (df.executed == "STOP"), "Stop rule")
    static = ["amount", "consent", "method", "reason", "periods", "settled_before", "streak"]
    require((df.groupby(PAIR)[static].nunique(dropna=False) == 1).all(), "Unmatched starts")
    df["attempts"] = df.executed.isin(["RETRY", "RETRY_NUDGE"]).astype(int)
    df["nudges"] = (df.executed == "RETRY_NUDGE").astype(int)
    df["paid"] = (df.result == "paid").astype(int)
    require(df.credit == df.paid*df.amount, "Unbacked credit")
    require((df.nudges == 0) | (df.consent & (df.reminders < df.cap)), "Reminder violation")
    require((df.attempts == 0) | ((df.recent < 2) & (df.retries < 3)), "Retry violation")
    require(groups["attempts"].cumsum() - df.attempts == df.retries, "Retry counter")
    require(groups["nudges"].cumsum() - df.nudges == df.reminders, "Reminder counter")
    # Only day 0 at day 2 and day 2 at day 7 lie strictly within the prior week.
    require(df.recent == groups["attempts"].shift(fill_value=0)*df.day.isin([2,7]), "Window")
    df["late"] = df.lookup * (df.step > 0)
    df["failed_read"] = df.lookup * (df.profile == "unavailable")
    df["changed"] = df.lookup * (df.before != df.executed)
    df["net"] = df.credit - df.lookup_fee - df.action_cost
    require((df.profile != "unknown") == (groups["lookup"].cumsum() > 0), "Read boundary")
    require(df.profile.isin(["unknown", "unavailable", "high", "low", "none"]), "Unknown profile")
    require((df.lookup == 1) | (groups["profile"].shift(fill_value="unknown") == df.profile),
            "Cached answer changed")
    require((df.lookup == 0) | (df.executed != "STOP"), "Read after stop")
    require(df.lag_days == df.run.map({k:v.get("lag_days", 0) for k,v in scenarios.items()}),
            "Snapshot mismatch")
    require((df.profile != "unavailable") | (df.run.map(
        {k:v["outage"] for k,v in scenarios.items()}) > 0), "Unexpected outage")
    totals = groups[METRICS].sum()
    require(totals.lookup.le(1) & totals.paid.le(1), "Repeated credit or lookup")
    require(len(totals) == config["customers"]*len(POLICIES)*len(scenarios), "Missing arm")
    require(df.customer.nunique() == config["customers"], "Wrong customer count")
    require(totals.net.sum() == df.net.sum(), "Unreconciled net")
    return totals


def discordance(totals):
    """Exploratory paired counts distinguish offsetting wins from identical credits."""
    left = totals.xs("eligible", level="policy")
    right = totals.xs("unrestricted", level="policy").reindex(left.index)
    pairs = pd.DataFrame({
        "both_read": (left.lookup == 1) & (right.lookup == 1),
        "eligible_alone_read": left.lookup > right.lookup,
        "unrestricted_alone_read": left.lookup < right.lookup,
        "neither_read": (left.lookup == 0) & (right.lookup == 0),
        "eligible_alone_paid": left.paid > right.paid,
        "unrestricted_alone_paid": left.paid < right.paid,
        "different_action_spend": left.action_cost != right.action_cost,
        "higher_net": left.net > right.net,
        "lower_net": left.net < right.net,
        "same_net": left.net == right.net,
    })
    return pairs.groupby(level="run").sum()


def contrasts(totals, config):
    grid = totals.net.unstack(["run", "policy"])
    require(not grid.isna().any().any(), "Missing pair")
    values = {}
    for run in config["scenarios"]:
        for a, b in [config["contrast"], ("eligible", "simple"), ("eligible", "disagreement"),
                     ("adaptive", "commit"), ("adaptive", "never"), ("adaptive", "always"),
                     ("eligible", "always_retry"), ("adaptive", "eligible")]:
            values[run, a+"-"+b] = grid[run, a] - grid[run, b]
    low, high = config["effect_modifier"]
    key = "-".join(config["contrast"])
    values["interaction", key] = values[low, key] - values[high, key]
    data = pd.DataFrame(values)
    data.columns.names = ["scenario", "contrast"]
    return bootstrap(data, config["resamples"], config["bootstrap_seed"])


def report(folder, out):
    manifest = json.loads((folder / "manifest.json").read_text())
    config = manifest["lock"]["design"]
    out.mkdir(parents=True, exist_ok=False)
    audits, all_rows, metrics, examples = [], [], [], {}
    for seed in config["seeds"][manifest["split"]]:
        info = json.loads((folder / f"{seed}.json").read_text())
        ledger = folder / f"{seed}.csv.gz"
        require(digest(ledger) == info["sha256"], "Changed raw ledger")
        df = pd.read_csv(ledger)
        totals = audit(df, seed, config)
        all_rows.append(totals)
        audits.append(dict(seed=seed, decisions=len(df), invoices=len(totals),
                           net=int(totals.net.sum()), blocked=int(totals.blocked.sum()),
                           duplicate_credits=0, repeated_lookups=0, violations=0,
                           sha256=info["sha256"]))
        for model, scores in info["metrics"].items():
            for arm, values in scores.items():
                metrics.append(dict(seed=seed, model=model, action=arm, **values))
        for label, run, policy, condition in [
            ("postponed", "standard", "adaptive", df.late == 1),
            ("changed", "standard", "eligible", df.changed == 1),
            ("skipped", "no_contact", "eligible", (df.lookup == 0) & (df.gain == 0)),
            ("timeout", "outage", "eligible", df.failed_read == 1)]:
            candidates = df[(df.run == run) & (df.policy == policy) & condition]
            if label not in examples and len(candidates):
                cid = candidates.customer.iloc[0]
                examples[label] = cid
                df[(df.run == run) & (df.customer == cid)].to_csv(out / f"{label}.csv", index=False)
    save(out / "audit.json", dict(seeds=audits, examples=examples))
    save(out / "manifest.json", manifest)
    result = pd.concat(all_rows)
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(out / "predictive_by_seed.csv", index=False)
    pred = metrics.groupby(["model","action"])[["brier","accuracy","auc","log_loss"]].mean()
    pred.to_csv(out / "predictive.csv")
    summary = result.groupby(["run","policy"])[METRICS].mean()
    summary["invoices"] = result.groupby(["run","policy"]).size()
    summary.to_csv(out / "policies.csv")
    discordance(result).to_csv(out / "discordance.csv")
    intervals = contrasts(result, config)
    intervals.to_csv(out / "intervals.csv", index=False)
    print(pred.xs("pooled", level="action"))
    print(intervals[(intervals.seed == "all") & (intervals.scenario == "interaction")])
    print(summary.loc["standard"].round(4).to_string())
    # Export the paired scenario contrasts as a build-time artifact for the offline UI.
    save(out / "study.json", dict(split=manifest["split"], scenarios=config["scenarios"],
         rows=summary.reset_index().to_dict("records"),
         intervals=intervals[intervals.seed == "all"].to_dict("records")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.input, args.output)
