"""Generate IEEE figures and tables from archived results, with numeric cross-checks."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

home = Path(__file__).resolve().parent
data = home/"data" if (home/"data").is_dir() else home.parents[1]/"results/reliability"


def load(name):
    return pd.read_csv(data/(name+".csv"))


def write(name, rows):
    (home/(name+".tex")).write_text("".join(" & ".join(cells)+r"\\"+"\n" for cells in rows))


arms = dict(retry="Retry", simple="Simple history", never="Never", always="Always",
            skip="Skip if barred", unrestricted="Unrestricted", eligible="Nominal",
            availability="Availability only", reliable="Reliability-aware")
worlds = ["reference", "liquidity", "fatigue"]
means = load("means").set_index(["world", "scenario", "model", "policy"]).sort_index()
paired = load("paired").set_index(means.index.names).sort_index()
forecast = load("predictions").set_index("model")
rep = load("replicates")
assert len(rep) == 12*3*(21+3)*9
assert np.allclose(rep.utility[rep.scenario == "main"],
                   (rep.net-5*rep.burden)[rep.scenario == "main"])
assert np.allclose(rep.net, rep.credit-rep.actions-rep.fees)
main = means.loc["reference", "main", "ensemble"]
diff = paired.loc["reference", "main", "ensemble"]
np.testing.assert_allclose(main.loc["reliable", "utility"]-main.loc[diff.index, "utility"],
                           diff.gain, atol=1e-8)
assert np.isclose(diff.loc["eligible", "gain"], 7.4305416667)
assert means.loc[("reference", "blind", "ensemble", "reliable"), "reads"] == 0
assert paired.loc[("reference", "clean", "ensemble", "eligible"), "gain"] == 0
rows = []
for arm, label in arms.items():
    x = main.loc[arm]
    ci = "--" if arm == "reliable" else (
        f"{diff.loc[arm,'gain']:.2f} [{diff.loc[arm,'lower']:.2f}, {diff.loc[arm,'upper']:.2f}]")
    rows.append([label, f"{x.utility:.2f}", f"{x.net:.2f}", f"{100*x.paid:.2f}",
                 f"{x.reads:.3f}", f"{x.reminders:.3f}", f"{x.retries:.3f}", ci])
write("policies", rows)
rows = []
for model, label in [("logistic", "Logistic"), ("catboost", "CatBoost"),
                     ("lightgbm", "LightGBM"), ("ensemble", "Ensemble")]:
    x = forecast.loc[model]
    rows.append([label, f"{x.brier:.5f}", f"{x.logloss:.5f}", f"{x.auc:.4f}",
                 f"{100*x.accuracy:.2f}", f"{x.ece:.4f}"])
write("metrics", rows)

blue, red, dark = "#13557a", "#af4b1c", "#2e3342"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Serif", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#83909f",
                     "axes.titleweight": "bold", "axes.titlesize": 8.4, "ytick.major.size": 0})


def interval(ax, y, row, color, marker):
    ax.errorbar(row.gain, y, xerr=[[row.gain-row.lower], [row.upper-row.gain]],
                fmt=marker, color=color, capsize=2.4, lw=1.15, ms=4)


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#d4dbe1", lw=.5)
    ax.axvline(0, ls="--", color=dark, lw=.65)
    ax.invert_yaxis()


def save(fig, name):
    fig.savefig(home/(name+".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


fig, (left, right) = plt.subplots(1, 2, figsize=(7.05, 2.35), layout="constrained")
for j, world in enumerate(worlds):
    for i, (arm, color, marker) in enumerate([("eligible", blue, "o"), ("never", red, "s")]):
        interval(left, j+(i-.5)*.29, paired.loc[world, "main", "ensemble", arm], color, marker)
left.set_yticks(range(3), ["Reference", "Late funds", "Fatigue"])
left.set_ylim(-.45, 2.80)
grid(left)
left.set_title("(a) Reliability-aware minus comparator")
left.set_xlabel("Paired utility difference (INR per invoice)")
for color, marker, label in [(blue, "o", "vs. nominal"), (red, "s", "vs. never")]:
    left.plot([], [], marker=marker, color=color, lw=1, ms=4, label=label)
left.legend(loc="lower right", fontsize=7, frameon=False, ncol=2, columnspacing=.9)
cases = dict(clean="Clean", timeout_only="Timeout", missing_only="Missing",
             stale_only="Noisy", main="Combined", blind="Uninformative")
for j, scenario in enumerate(cases):
    interval(right, j, paired.loc["reference", scenario, "ensemble", "eligible"], blue, "o")
right.set_yticks(range(len(cases)), cases.values())
right.set_ylim(-.5, len(cases)-.5)
grid(right)
right.set_title("(b) Reference population, vs. nominal")
right.set_xlabel("Paired utility difference (INR per invoice)")
save(fig, "effects")

fig, ax = plt.subplots(figsize=(3.44, 2.02), layout="constrained")
burden = [0, 5, 20, 60, 120]
for k, color, marker, label in [("reliable", blue, "o", "Reliability-aware"),
                                 ("eligible", red, "s", "Nominal"), ("never", dark, "^", "Never")]:
    vals = [means.loc[("reference", "two" if b == 5 else f"burden_{b}", "ensemble", k),
                      "reminders"] for b in burden]
    ax.plot(burden, vals, marker=marker, color=color, label=label, ms=3, lw=1.1)
ax.set_ylabel("Reminders per invoice")
ax.set_xlabel("Burden price (INR per squared count)")
ax.set_xticks([0, 20, 60, 120])
ax.grid(axis="y", color="#d4dbe1", lw=.5)
ax.legend(frameon=False, fontsize=6.8, ncol=3, loc="lower center",
          bbox_to_anchor=(.5, .97), handlelength=1, columnspacing=.9)
save(fig, "burden")
