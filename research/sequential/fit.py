"""Select probability models on development Brier score, never on test revenue."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline

from research.sequential.features import smoothed
from research.actions import CANDIDATES
from research.history import PROFILES, history, randomized
from research.run import save
from research.train import FEATURES, classifier, digest, features, records

DESIGN = Path(__file__).with_name("design.json")
ROOT = Path("results/sequential")
ARMS = FEATURES + ["history"]


def design():
    config = json.loads(DESIGN.read_text())
    seeds = [s for group in config["seeds"].values() for s in group]
    if len(set(seeds)) != len(seeds) or min(seeds) <= 2000:
        raise ValueError("Use distinct new seed families, excluding the pilot")
    return config


def scores(y, p):
    return dict(n=len(y), brier=brier_score_loss(y, p), accuracy=accuracy_score(y, p >= .5),
                auc=roc_auc_score(y, p), log_loss=log_loss(y, p, labels=[0, 1]))


def metrics(data, models):
    out = {}
    for name, model in models.items():
        p = np.empty(len(data))
        out[name] = {}
        for a in CANDIDATES:
            mask = data.action == a
            x = data.loc[mask, ARMS]
            p[mask] = model[a].predict_proba(x)[:, 1]
            out[name][a.value] = scores(data.paid[mask], p[mask])
        out[name]["pooled"] = scores(data.paid, p)
    return out


def train(folder):
    config = design()
    folder.mkdir(parents=True, exist_ok=False)
    train, _ = records(config, "train")
    dev, _ = records(config, "dev")
    models = {"logistic": {}, "boosted": {}, "smoothed": {}}
    for a in CANDIDATES:
        subset = train[train.action == a]
        if subset.paid.nunique() != 2 or subset.paid.value_counts().min() < 100:
            raise ValueError("Insufficient support for " + a.value)
        models["logistic"][a] = classifier(True).fit(subset[ARMS], subset.paid)
        models["smoothed"][a] = smoothed().fit(subset[ARMS], subset.paid)
        models["boosted"][a] = make_pipeline(
            classifier(True)[0].set_params(sparse_threshold=0),
            HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=9, learning_rate=.065,
                                           min_samples_leaf=60, l2_regularization=3,
                                           early_stopping=False, random_state=32)
        ).fit(subset[ARMS], subset.paid)
    # The planner updates its beliefs on failures, so it needs a day-zero prior.
    initial = train[train.step == 0]
    prior = classifier().fit(initial[FEATURES], initial.history)
    if set(prior.classes_) != set(PROFILES):
        raise ValueError("Missing history class")
    report = metrics(dev, models)
    winner = min(models, key=lambda k: report[k]["pooled"]["brier"])
    path = folder / "models.joblib"
    joblib.dump((models, prior), path)
    lock = dict(design=config, selected=winner, dev=report, model_hash=digest(path),
                train_counts=train.groupby(["action", "paid"]).size().unstack().to_dict("index"),
                features=ARMS, history_prior=FEATURES)
    save(folder / "selection.json", lock)
    print(json.dumps(lock, indent=2))


def evaluate_randomized(cases, models):
    """Score the assigned action only. Never pass outcomes to the planner."""
    rows = []
    for inv, events in cases:
        h = history(events, inv.customer)
        for s, event in randomized(inv):
            if event.action in CANDIDATES:
                rows.append(dict(features(s), action=event.action, paid=event.paid, history=h))
    return metrics(pd.DataFrame(rows), models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "training")
    train(parser.parse_args().output)
