"""Make vector figures from the independently audited holdout."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "results" / "followup"
summary = pd.read_csv(DATA / "policies.csv").set_index(["run","policy"])
intervals = pd.read_csv(DATA / "intervals.csv")
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False,
                     "axes.edgecolor": "#bcc6cb", "axes.titleweight": "bold"})
teal, rust = "#00626c", "#a33313"
fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.45), layout="constrained")
runs = ["no_contact", "standard", "two_contacts", "free", "expensive", "outage", "stale", "drift"]
labels = ["No reminders", "One reminder", "Two reminders", "Free read", "INR 10 read",
          "20% outage", "60-day lag", "Half response"]
y = np.arange(len(runs))
for ax in axes:
    ax.invert_yaxis()
    ax.set_yticks(y, labels)
    ax.grid(axis="x", color="#e8edef")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
for i,(policy, label, color, mark) in enumerate([
        ("eligible","Eligible",teal,"o"), ("unrestricted","Unrestricted",rust,"s")]):
    points = [summary.loc[(run,policy),"lookup"] for run in runs]
    axes[0].scatter(points, y+(i-.5)*.28, c=color, marker=mark, s=16, label=label)
axes[0].set_xlim(-.02,1)
axes[0].legend(loc="lower right", frameon=False, fontsize=7)
axes[0].set_title("History reads per invoice")
axes[1].set_title("Eligible minus unrestricted (INR)")
data=intervals[(intervals.seed=="all") & (intervals.contrast=="eligible-unrestricted")].set_index("scenario").loc[runs]
axes[1].axvline(0, c="#647175", lw=.9)
axes[1].hlines(y, data.lower, data.upper, color=teal, lw=1.6)
axes[1].scatter(data.difference, y, color=teal, s=15)
fig.savefig(HERE/"effect.pdf", metadata={"CreationDate":None})
