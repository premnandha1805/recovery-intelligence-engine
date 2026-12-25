"""Matched policy evaluation. One append-only compressed ledger per independent seed."""
import argparse
import csv
import gzip
import json
import platform
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from random import Random

import joblib
import numpy as np
import pandas as pd

from policy.cost_config import ACTION_COSTS
from research.actions import CANDIDATES, DAYS, STOP, eligible
from research.environment import Environment
from research.history import PROFILES, history, population
from research.router import Router, best
from research.run import check, save
from research.sequential.fit import ROOT, design, evaluate_randomized
from research.sequential.planner import build, successor
from research.train import MODEL, digest, features, history_weights

LOCK = Path(__file__).with_name("lock.json")
POLICIES = ("eligible", "unrestricted", "disagreement", "simple", "always_retry",
            "never", "always", "commit", "adaptive")
PILOT_HASH = "df663ae422c4b3ec78219bbb17f319abb8426b8989c9c0f1f282a61611cb3238"


def tool(events, customer, scenario):
    if Random(f"{customer}/outage").random() < scenario["outage"]:
        raise TimeoutError
    return history(events, customer, cutoff=-scenario.get("lag_days", 0))


def patterns(initial, active=()):
    """Possible public counter states under the widest cap, independent of outcomes."""
    yield initial.step, initial.retries, initial.reminders, initial.recent
    if initial.step + 1 < len(DAYS):
        for a in eligible(initial):
            if a != STOP:
                yield from patterns(*successor(initial, a, active))


def predictions(cases, models, prior):
    # The feature list excludes consent/cap. Enumerate a superset once per batch.
    template = replace(cases[0][0].initial, streak=0, consent=True, cap=2)
    keys = sorted(set(patterns(template)))
    x = pd.DataFrame([features(inv.initial) for inv, _ in cases])
    weights = history_weights({"history": prior}, x)
    frames = [x.assign(step=j, retries=r, reminders=m, recent=k) for j,r,m,k in keys]
    states = pd.concat(frames, ignore_index=True)
    expanded = pd.concat([states.assign(history=h) for h in PROFILES], ignore_index=True)
    cube = np.stack([models[a].predict_proba(expanded)[:, 1] for a in CANDIDATES])
    cube = cube.reshape(3, 3, len(keys), len(cases)).transpose(3, 2, 0, 1)
    for w, table in zip(weights.tolist(), cube.tolist(), strict=True):
        yield w, dict(zip(keys, table, strict=True))


def probability(table, s, a):
    return table[s.step, s.retries, s.reminders, s.recent][CANDIDATES.index(a)]


def immediate(plan, proba):
    s = plan.state
    allowed = eligible(s)
    if STOP in allowed:
        return None, 0.
    values = [[s.amount * proba(s, a)[i] - ACTION_COSTS[a] for a in CANDIDATES]
              for i in range(len(PROFILES))]
    means = [sum(w*v for w, v in zip(plan.belief, col)) for col in zip(*values)]
    chosen = best(means, allowed)
    disagreement = sum(w for w, row in zip(plan.belief, values)
                       if best(row, allowed) != chosen)
    return (values, plan.belief), disagreement


def replay(inv, name, scenario, policy, root, proba, read, threshold):
    env = Environment(inv, name, policy, scenario["fee"])
    mode = {"eligible": "proposed", "disagreement": "never"}.get(policy, policy)
    router = (Router(mode, env.fee, 0, read)
              if policy not in ("adaptive", "commit", "always", "never") else None)
    profile = "unknown"
    plan = root
    rows = []
    while True:
        if plan.state != env.state:
            raise ValueError("Planner and simulator disagree about public state")
        pred, disagreement = immediate(plan, proba)
        if router:
            if policy == "disagreement":
                router.policy = "always" if disagreement >= threshold else "never"
            decision = router.decide(env.state, pred)
        else:
            decision = plan.decide(policy, profile, read)
        row = env.step(env.state.step, decision)
        row.update(disagreement=disagreement, high=plan.belief[0], low=plan.belief[1],
                   none=plan.belief[2], read_now=plan.read_value, defer=plan.defer.value,
                   no_read=plan.never.value, lag_days=scenario.get("lag_days", 0))
        rows.append(row)
        profile = decision.profile
        if row["result"] != "failed":
            break
        plan = plan.children[decision.action]
    check(rows)
    return rows


def run_seed(seed, split, lock, folder, model_path):
    config = lock["design"]
    isolated = dict(config, seeds={split: [seed]})
    cases = list(population(isolated, split))
    models, prior = joblib.load(model_path)
    selected = models[lock["selected"]]
    if digest(MODEL) != PILOT_HASH:
        raise ValueError("Reproduce the six-day baseline before evaluation")
    models["pilot"] = joblib.load(MODEL)
    metrics = evaluate_randomized(cases, models)
    path = folder / f"{seed}.csv.gz"
    with gzip.open(path, "xt", compresslevel=1, newline="") as stream:
        writer = None
        for (inv, events), (weights, table) in zip(
                cases, predictions(cases, selected, prior), strict=True):
            proba = partial(probability, table)
            for name, scenario in config["scenarios"].items():
                s = replace(inv.initial, cap=scenario["cap"])
                scale = scenario.get("response_scale", 1)
                current = replace(inv, initial=s, retry_response=inv.retry_response*scale,
                                  nudge_response=inv.nudge_response*scale)
                root = build(s, weights, proba, scenario["fee"], scenario["outage"])
                read = partial(tool, events, inv.customer, scenario)
                for policy in POLICIES:
                    rows = replay(current, name, scenario, policy, root, proba, read,
                                  config["disagreement_threshold"])
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                        writer.writeheader()
                    writer.writerows(rows)
    return dict(seed=seed, sha256=digest(path), metrics=metrics)


def run(split, out, model_dir, jobs):
    lock = json.loads(LOCK.read_text())
    model_path = model_dir / "models.joblib"
    if (lock["design"] != design() or lock["model_hash"] != digest(model_path)
            or json.loads((model_dir / "selection.json").read_text()) != lock):
        raise ValueError("Protocol or training artifact differs from lock")
    out.mkdir(parents=True, exist_ok=False)
    save(out / "manifest.json", dict(lock=lock, split=split, policies=POLICIES,
         python=platform.python_version(), pilot_hash=PILOT_HASH,
         revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()))
    task = partial(run_seed, split=split, lock=lock, folder=out, model_path=model_path)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for result in pool.map(task, lock["design"]["seeds"][split]):
            save(out / f"{result['seed']}.json", result)
            print("Verified seed", result["seed"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=["dev", "test"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--models", type=Path, default=ROOT / "training")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    run(args.split, args.output or ROOT / args.split, args.models, args.jobs)
