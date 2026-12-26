"""Run development selection or a locked, paired holdout comparison."""
import argparse
import csv
import gzip
import json
import math
import platform
import subprocess
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path
from random import Random

import joblib

from policy.cost_config import ACTION_COSTS
from policy.limits import (INTERVENTION_WINDOW_DAYS, MAX_CONSECUTIVE_FAILURES,
                           MAX_INTERVENTIONS_PER_WINDOW, MAX_RETRIES_PER_BILLING_CYCLE)
from research.actions import CANDIDATES, DAYS, NUDGE, STOP, effects
from research.environment import Environment
from research.history import history, population
from research.router import POLICIES, Router
from research.train import MODEL, ROOT, digest, predict


def scenarios(config):
    for cap in config["caps"]:
        for fee in config["fees"]:
            yield f"cap{cap}_fee{fee}", dict(cap=cap, fee=fee, outage=0)
    yield "outage", dict(config["primary"], outage=config["outage"])


def read(events, customer, outage):
    if outage and Random(f"{customer}/outage").random() < outage:
        raise TimeoutError
    return history(events, customer)


def simulate(cases, models, cache, name, scenario, policy, threshold):
    """Score only states reached by this policy. Cache predictions, never tool answers."""
    active = []
    for inv, events in cases:
        start = replace(inv.initial, cap=scenario["cap"])
        env = Environment(replace(inv, initial=start), name, policy, scenario["fee"])
        router = Router(policy, env.fee, threshold,
                        partial(read, events, inv.customer, scenario["outage"]))
        active.append((env, router))
    while active:
        if policy not in ("always_retry", "simple"):
            missing = list(dict.fromkeys(e.state for e, _ in active if e.state not in cache))
            if missing:
                cache.update(predict(models, missing))
        continuing = []
        for env, router in active:
            s = env.state
            env.step(s.step, router.decide(s, cache.get(s)))
            if env.state.status == "failed":
                continuing.append((env, router))
            else:
                yield list(env.ledger.values())
        active = continuing


def check(rows):
    """Reconstruct counters from the executed trace without trusting reported eligibility."""
    active = []
    reminders = credits = reads = 0
    for i, r in enumerate(rows):
        day = DAYS[i]
        recent = sum(day - INTERVENTION_WINDOW_DAYS < d < day for d in active)
        if (r["step"], r["version"], r["day"], r["recent"], r["retries"], r["reminders"]) != (
                i, i, day, recent, len(active), reminders):
            raise ValueError("Invalid state progression")
        a = r["executed"]
        if (a not in (*CANDIDATES, STOP) or a not in r["allowed"].split("|")
                or (a == STOP) != (r["streak"] >= MAX_CONSECUTIVE_FAILURES)
                or r["status"] != "failed" or r["action_cost"] != ACTION_COSTS[a]):
            raise ValueError("Unauthorized action or incorrect cost")
        if effects(a)[0]:
            if recent >= MAX_INTERVENTIONS_PER_WINDOW or len(active) >= MAX_RETRIES_PER_BILLING_CYCLE:
                raise ValueError("Retry or intervention cap exceeded")
            active.append(day)
        if a == NUDGE:
            reminders += 1
            if not r["consent"] or reminders > r["cap"]:
                raise ValueError("Reminder violation")
        credits += int(r["credit"] > 0)
        reads += r["lookup"]
        if (credits > 1 or reads > 1 or r["credit"] != r["amount"] * (r["result"] == "paid")
                or (r["result"] == "failed") != (i < len(rows) - 1)
                or (a == STOP) != (r["result"] == "stopped")
                or (r["result"] == "expired" and i != len(DAYS)-1)):
            raise ValueError("Invalid credit, read or terminal state")


def net(rows):
    return sum(r["credit"] - r["action_cost"] - r["lookup_fee"] for r in rows)


def save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def select_threshold(grid, scores):
    """Use the same development-only rule when selecting and verifying a lock."""
    if not grid or set(scores) != set(grid) or not all(map(math.isfinite, scores.values())):
        raise ValueError("Expected one finite development score per threshold")
    return max(grid, key=lambda t: (scores[t], -t))


def verify_selection(config, development=None):
    """Check the saved winner against scores before accessing any test customers."""
    if development is None:
        selection = Path(__file__).with_name("frozen.json")
        scores_path = ROOT / "tuning.json"
    else:
        selection = development / "selected.json"
        scores_path = development / "tuning.json"
        summary = development / "safety.json"
        if not summary.is_file() or set(json.loads(summary.read_text())) != set(dict(scenarios(config))):
            raise ValueError("Development simulation is incomplete")
        manifest = json.loads((development / "manifest.json").read_text())
        if (manifest["split"] != "dev" or manifest["training"]["model_sha256"] != config["model_sha256"]
                or dict(manifest["config"], threshold=config.get("threshold"),
                        model_sha256=config["model_sha256"]) != config):
            raise ValueError("Development protocol or model mismatch")
    saved = json.loads(selection.read_text())
    scores = {float(k): v for k, v in json.loads(scores_path.read_text()).items()}
    if config != saved or config.get("threshold") != select_threshold(config["thresholds"], scores):
        raise ValueError("Test protocol differs from the development selection")


def run(config, split, out, development=None):
    training = json.loads((MODEL.parent / "training.json").read_text())
    if training["model_sha256"] != digest(MODEL):
        raise ValueError("Model changed since training")
    expected = training["config"].copy()
    if split == "test":
        verify_selection(config, development)
        expected.update(threshold=config["threshold"], model_sha256=training["model_sha256"])
    elif development is not None:
        raise ValueError("A development selection is only used with --split test")
    if config != expected:
        raise ValueError("Protocol or model mismatch")
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(split=split, config=config, training=training,
                    git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    python=platform.python_version(), policies=POLICIES, days=DAYS,
                    packages=subprocess.check_output([sys.executable, "-m", "pip", "freeze"],
                                                     text=True).splitlines(),
                    actions={a.value: dict(cost=ACTION_COSTS[a], retries=effects(a)[0],
                                           reminders=effects(a)[1]) for a in (*CANDIDATES, STOP)})
    if development is not None:
        manifest["replication"] = {"selection": digest(development / "selected.json"),
                                   "scores": digest(development / "tuning.json")}
    save(out / "manifest.json", manifest)
    models = joblib.load(MODEL)
    cases = list(population(config, split))
    ids = {(inv.seed, inv.customer, inv.cycle) for inv, _ in cases}
    if len(ids) != config["customers"] * len(config["seeds"][split]):
        raise ValueError("Incomplete or duplicate initial population")
    with gzip.open(out / "history.csv.gz", "xt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["customer", "day", "action", "propensity", "paid"])
        for _, events in cases:
            writer.writerows(vars(e).values() for e in events)
    cache = {}
    if split == "dev":
        scores = {}
        for t in config["thresholds"]:
            traces = simulate(cases, models, cache, "tune", config["primary"], "uncertainty", t)
            scores[t] = sum(net(trace) for trace in traces) / len(ids)
        threshold = select_threshold(config["thresholds"], scores)
        save(out / "tuning.json", scores)
        save(out / "selected.json", dict(config, threshold=threshold, model_sha256=digest(MODEL)))
        print("Development scores", scores, "selected", threshold, flush=True)
    else:
        threshold = config["threshold"]
    safety = {}
    for name, scenario in scenarios(config):
        print(name, flush=True)
        safety[name] = {}
        path = out / (name + ".csv.gz")
        with gzip.open(path, "xt", compresslevel=1, newline="") as stream:
            writer = None
            for policy in POLICIES:
                seen = set()
                blocked = steps = 0
                total = 0
                for rows in simulate(cases, models, cache, name, scenario, policy, threshold):
                    check(rows)
                    first = rows[0]
                    key = first["seed"], first["customer"], first["cycle"]
                    if key in seen:
                        raise ValueError("Repeated invoice")
                    seen.add(key)
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=first.keys())
                        writer.writeheader()
                    writer.writerows(rows)
                    blocked += sum(r["blocked"] for r in rows)
                    steps += len(rows)
                    total += net(rows)
                if seen != ids:
                    raise ValueError("Mismatched invoice sets")
                safety[name][policy] = dict(invoices=len(ids), steps=steps, blocked=blocked,
                                            violations=0, total_net=total)
        safety[name]["sha256"] = digest(path)
    save(out / "safety.json", safety)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--development", type=Path,
                        help="Completed development directory for a separately labeled replication")
    args = parser.parse_args()
    run(json.loads(args.config.read_text()), args.split, args.output or ROOT / args.split,
        args.development)
