"""Conditional forecasts for a synthetic one-use binary response record."""
from itertools import product

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

DAYS = (0, 1, 2, 3, 5, 7, 14)
WORLDS = ("reference", "liquidity", "fatigue")
GRID = np.array(list(product(range(4), range(2), DAYS, range(3))))
HIGH = np.array([.18, .38, .62, .82])


def law(world, x, h, d, a, reminders=0):
    """Private settlement law. Policy code never sees this table."""
    base = .08 + .055*x
    retry = .12 - .035*x + .065*(1-2*h)
    contact = .32*h - .115*(1-h)
    if world == "reference":
        p = base + (a > 0)*retry + (a == 2)*contact - .006*d
    elif world == "liquidity":
        # Late funds, little information about the success of a retry.
        p = expit(-2.8 + .45*x + .095*d + (a > 0)*(.15 + .78*(d >= 5))
                  + (a == 2)*(.65*h-.25))
    elif world == "fatigue":
        p = base + (a > 0)*(.08-.04*x+.16*h) - .004*d
        p += (a == 2)*(.06-.17*h-.12*reminders)
    else:
        raise ValueError(world)
    return np.clip(p, .01, .98)


def sample(seed, n):
    rng = np.random.default_rng(seed)
    x = rng.integers(4, size=n)
    h = (rng.random(n) < HIGH[x]).astype(int)
    d, a = rng.choice(DAYS, n), rng.integers(3, size=n)
    y = (rng.random(n) < law("reference", x, h, d, a)).astype(int)
    return np.column_stack([x, h, d, a]), y


def features(rows):
    x, h, d, a = rows.T
    # Full stratum/profile/action interaction, plus elapsed days.
    return np.column_stack([np.eye(24)[(2*x+h)*3+a], d/14])


def diagnostics(y, p):
    bins = np.minimum(9, (p*10).astype(int))
    return dict(brier=brier_score_loss(y, p), auc=roc_auc_score(y, p),
                logloss=log_loss(y, p), accuracy=((p >= .5) == y).mean(),
                ece=np.abs(np.bincount(bins, weights=p-y)).sum()/len(y))


def train(seed):
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier

    train_x, train_y = sample(seed, 18000)
    cal_x, cal_y = sample(seed+1, 6000)
    test_x, test_y = sample(seed+2, 6000)
    x, h = train_x[:, :2].T
    prior = (1+np.bincount(x, weights=h))/(2+np.bincount(x))
    models = {
        "logistic": LogisticRegression(max_iter=500),
        "catboost": CatBoostClassifier(iterations=110, depth=5, learning_rate=.09,
                                      allow_writing_files=False, verbose=False,
                                      thread_count=1, random_seed=seed),
        "lightgbm": LGBMClassifier(n_estimators=70, num_leaves=12, min_child_samples=60,
                                   learning_rate=.07, random_state=seed, n_jobs=1,
                                   verbosity=-1, deterministic=True, force_col_wise=True),
    }
    predictions, scores = {}, {}
    for name, model in models.items():
        def transform(rows):
            return features(rows) if name == "logistic" else pd.DataFrame(rows)

        model.fit(transform(train_x), train_y)
        raw = model.predict_proba(transform(np.vstack([cal_x, test_x, GRID])))[:, 1]
        logits = logit(np.clip(raw, 1e-6, 1-1e-6))[:, None]
        calibrator = LogisticRegression(C=1000).fit(logits[:len(cal_y)], cal_y)
        predictions[name] = calibrator.predict_proba(logits[len(cal_y):])[:, 1]
        scores[name+"_raw"] = diagnostics(test_y, raw[len(cal_y):-len(GRID)])
    predictions["ensemble"] = np.mean(list(predictions.values()), axis=0)
    tables = {}
    for name, pred in predictions.items():
        scores[name] = diagnostics(test_y, pred[:len(test_y)])
        tables[name] = pred[len(test_y):].reshape(4, 2, len(DAYS), 3)
    return prior, tables, scores
