"""Fit only on uniformly randomized eligible actions in training invoices."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from policy.cost_config import ACTION_COSTS
from research.actions import CANDIDATES, STOP
from research.history import PROFILES, history, population, randomized

ROOT = Path("results/six_day")
MODEL = ROOT / "models" / "estimators.joblib"
NUMERIC = ["amount", "step", "retries", "recent", "reminders", "periods",
           "settled_before", "streak"]
CATEGORICAL = ["method", "reason"]
FEATURES = NUMERIC + CATEGORICAL


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def features(state):
    return {name: getattr(state, name) for name in FEATURES}


def records(config, split):
    if split not in {"train", "dev"}:
        raise ValueError("Holdout excluded from training and model validation")
    rows, past = [], []
    for inv, events in population(config, split):
        past.extend(events)
        h = history(events, inv.customer)
        for s, event in randomized(inv):
            if event.action != STOP:
                rows.append({**features(s), **vars(event), "history": h})
    return pd.DataFrame(rows), pd.DataFrame(past)


def classifier(with_history=False):
    cat = CATEGORICAL + (["history"] if with_history else [])
    transform = ColumnTransformer([
        ("scale", StandardScaler(), NUMERIC),
        ("encode", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
    return make_pipeline(transform, LogisticRegression(max_iter=1000))


def history_weights(models, x):
    model = models["history"]
    if model is None:
        return np.tile(models["prior"], (len(x), 1))
    return model.predict_proba(x)[:, [list(model.classes_).index(h) for h in PROFILES]]


def predict(models, states):
    """Batch inference for a decision time. Columns follow CANDIDATES order."""
    x = pd.DataFrame([features(s) for s in states])
    weights = history_weights(models, x)
    scenarios = pd.concat([x.assign(history=h) for h in PROFILES], ignore_index=True)
    values = np.stack([
        scenarios.amount.to_numpy() * models[a].predict_proba(scenarios)[:, 1]
        - ACTION_COSTS[a] for a in CANDIDATES
    ], axis=1).reshape(len(PROFILES), len(x), len(CANDIDATES)).transpose(1, 0, 2)
    return dict(zip(states, zip(values.tolist(), weights.tolist(), strict=True), strict=True))


def fit(train, dev):
    counts = train.history.value_counts().reindex(PROFILES, fill_value=0)
    models = {"history": None, "prior": (counts / counts.sum()).to_numpy()}
    if counts.min() >= 10:
        models["history"] = classifier().fit(train[FEATURES], train.history)
    weights = history_weights(models, dev[FEATURES])
    truth = dev.history.to_numpy()[:, None] == np.array(PROFILES)
    report = dict(features=FEATURES, optional="history", history_counts=counts.to_dict(),
                  fallback=models["history"] is None,
                  history_brier=float(np.mean(np.sum((weights - truth)**2, axis=1))),
                  actions={})
    for a in CANDIDATES:
        rows = train[train.action == a]
        check = dev[dev.action == a]
        labels = rows.paid.value_counts().reindex([0, 1], fill_value=0)
        if labels.min() < 20:
            raise ValueError(f"Increase training sample for {a.value}: {labels.to_dict()}")
        columns = FEATURES + ["history"]
        models[a] = classifier(True).fit(rows[columns], rows.paid)
        prob = models[a].predict_proba(check[columns])[:, 1]
        report["actions"][a.value] = dict(train=labels.to_dict(), dev=len(check),
                                           dev_brier=brier_score_loss(check.paid, prob))
    return models, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    config = json.loads(parser.parse_args().config.read_text())
    MODEL.parent.mkdir(parents=True, exist_ok=False)
    data = {}
    for split in ("train", "dev"):
        data[split], past = records(config, split)
        for name, table in [("events", past), ("assignments", data[split])]:
            table.to_csv(MODEL.parent / f"{split}_{name}.csv.gz", index=False)
    models, report = fit(**data)
    joblib.dump(models, MODEL)
    report["model_sha256"] = digest(MODEL)
    report["config"] = config
    output = json.dumps(report, indent=2)
    (MODEL.parent / "training.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
