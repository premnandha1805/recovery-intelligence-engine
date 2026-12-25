from pathlib import Path

import pandas as pd
import pytest

from research.sequential.report import audit, discordance

FOLDER = Path(__file__).resolve().parents[2] / "results" / "followup"
CONFIG = {"customers": 1, "scenarios": {"standard": {"fee": 2, "cap": 1, "outage": 0}}}


@pytest.fixture
def trace():
    return pd.read_csv(FOLDER / "postponed.csv")


def test_reconcile_sample_and_dashboard(trace):
    totals = audit(trace, 2301, CONFIG)
    assert totals.xs("adaptive", level="policy").net.item() == 972
    paired = discordance(totals).loc["standard"]
    assert paired.both_read == paired.same_net == 1
    assert paired.eligible_alone_paid == paired.unrestricted_alone_paid == 0
    assert (FOLDER / "study.json").read_bytes() == (
        FOLDER.parents[1] / "frontend/src/data/study.json").read_bytes()


@pytest.mark.parametrize("column,value,message", [
    ("credit", 0, "Unbacked credit"),
    ("step", 0, "Step gap"),
    ("reminders", 0, "Reminder counter"),
    ("lag_days", 60, "Snapshot mismatch"),
    ("profile", "none", "Cached answer changed"),
    ("lookup_fee", 2, "Fee mismatch"),
    ("recent", 0, "Window"),
])
def test_tampered_terminal_row_is_detected(trace, column, value, message):
    index = trace.index[trace.policy == "adaptive"][-1]
    assert trace.loc[index, column] != value
    trace.loc[index, column] = value
    with pytest.raises(ValueError, match=message):
        audit(trace, 2301, CONFIG)


def test_incomplete_trial_is_detected(trace):
    with pytest.raises(ValueError, match="Missing arm"):
        audit(trace[trace.policy != "commit"].copy(), 2301, CONFIG)
