"""Nonlinear summaries of observed periods, with smoothing for short histories."""
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def expand(x):
    return x.assign(rate=(x.settled_before + 1) / (x.periods + 2),
                    unpaid=x.periods - x.settled_before,
                    cold=(x.periods == 0).astype(int),
                    period_result=x.periods.astype(str) + "/" + x.settled_before.astype(str))


def smoothed():
    transform = ColumnTransformer([
        ("summary", StandardScaler(), ["rate", "unpaid", "streak", "cold"]),
        ("indicators", OneHotEncoder(handle_unknown="ignore"),
         ["reason", "history", "step", "period_result", "retries", "reminders", "recent"]),
    ])
    return make_pipeline(FunctionTransformer(expand), transform,
                         LogisticRegression(C=.15, max_iter=1000))
