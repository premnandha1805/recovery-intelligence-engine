"""Rebuild vector figures and check the values used in the manuscript."""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


root = Path(__file__).resolve().parent
data = root / "data" if (root / "data").is_dir() else root.parent / "results/followup"
paper = (root / ("main.tex" if (root / "main.tex").exists() else "recovery.tex")).read_text()

def read(file):
    if file in ("timing", "switches") and not (root / "data").is_dir():
        return pd.read_csv(root / (file + ".csv"))
    if file == "pilot" and not (data / "pilot.csv").exists():
        return pd.read_csv(root.parent / "results/six_day/test/analysis/intervals.csv")
    return pd.read_csv(data / (file + ".csv"))

pol=read('policies').set_index(['run','policy'])
ci=read('intervals')
p=pol.loc['standard']
caps=['no_contact','standard','two_contacts']
pairs=read('discordance').set_index('run')
def counts(rows, column):
    return np.rint(rows[column]*rows.invoices).astype(int)

assert len(pol)==72 and (pol.invoices==9000).all()
assert pairs[['eligible_alone_paid','unrestricted_alone_paid']].sum().sum()==0
assert read("predictive_by_seed").query('model=="smoothed" and action=="pooled"').n.sum()==16458
assert sum(s["decisions"] for s in json.loads((data / 'audit.json').read_text())["seeds"])==1152747
assert len(read("pilot").query('run=="cap1_fee2" and seed=="all" and comparator=="uncertainty"'))==1
for s,row in pol.iterrows():
    assert abs(row.credit-row.action_cost-row.lookup_fee-row.net)<1e-7
for key,frame in read("timing").groupby(["run","policy"]):
    row=pol.loc[key]
    assert frame.reads.sum()==round(row.lookup*row.invoices)
    assert frame.switched.sum()==round(row.changed*row.invoices)
# Check printed table rows against the rounded values in the source files.


def check_row(label, expected):
    line, = [row for row in paper.splitlines() if row.startswith(label + " &")]
    cells = line.split("&")[1:]
    assert len(cells) == len(expected)
    for cell, (value, places) in zip(cells, expected, strict=True):
        cell = cell.replace("\\textbf", "").strip(" {}\\").replace(",", "")
        unit = Decimal(1).scaleb(-places)
        assert Decimal(cell) == Decimal(str(value)).quantize(unit, rounding=ROUND_HALF_UP), (label, cell, value)


for label, key in [("Both read", "both_read"), ("Eligible only", "eligible_alone_read"),
                   ("Unrestricted only", "unrestricted_alone_read"), ("Neither read", "neither_read"),
                   ("Eligible net higher", "higher_net"), ("Eligible net lower", "lower_net"),
                   ("Equal net", "same_net")]:
    check_row(label, [(pairs.loc[cap, key], 0) for cap in caps])

for label, key in [("Always retry", "always_retry"), ("History rule", "simple"),
                   ("Disagreement", "disagreement"), ("Unrestricted gain", "unrestricted"),
                   ("Eligible gain", "eligible"), ("Never read", "never"),
                   ("Immediate read", "always"), ("Day-zero commitment", "commit"),
                   ("Adaptive timing", "adaptive")]:
    row = p.loc[key]
    check_row(label, [(row.net, 2), (100 * row.paid, 2), (row.lookup, 3), (row.nudges, 3),
                      (row.attempts, 3), (row.lookup_fee, 2), (row.action_cost, 2)])

models = read("predictive").query("action == 'pooled'").set_index("model")
for label, key in [("Pilot logistic", "pilot"), ("Refitted logistic", "logistic"),
                   ("Boosted trees", "boosted"), ("Smoothed logistic", "smoothed")]:
    row = models.loc[key]
    check_row(label, [(row.brier, 5), (row.log_loss, 5), (row.auc, 5), (100 * row.accuracy, 2)])

switches = read("switches").query("policy == 'eligible'").set_index(["run", "before", "executed"])
assert switches.loc[("standard", "RETRY", "RETRY_NUDGE"), "reads"] == 1650
assert switches.loc[("standard", "RETRY_NUDGE", "RETRY"), "reads"] == 468
assert switches.loc[("no_contact", "RETRY", "WAIT"), "reads"] == 58
assert switches.loc[("no_contact", "WAIT", "RETRY"), "reads"] == 1

effects=ci.query("scenario=='interaction'").set_index('seed')
def total(run):
    group=pol.loc[run]
    return round(9000*(group.loc['eligible','net']-group.loc['unrestricted','net']))
assert (total('no_contact'),total('standard'))==(10329,114)
assert np.isclose(effects.loc["all","difference"],(10329-114)/9000)
assert (read('postponed').query("policy=='adaptive'").net.sum()==972)
plt.rcParams.update({'font.size':8,'font.family':'DejaVu Serif','pdf.fonttype':42,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#758493','axes.linewidth':.6,'xtick.major.width':.6,
    'ytick.major.size':0,'axes.titleweight':'bold','axes.titlesize':8.6})
blue,contrast='#114f75','#ad4d15'
def finish(name):
    plt.savefig(root/(name+'.pdf'), metadata={'CreationDate':None})
    plt.close()
def grid(ax):
    ax.grid(axis='x',color='#d5dce3',lw=.5)
    ax.set_axisbelow(True)

fig,(a,b)=plt.subplots(1,2,figsize=(7.1,2.16),layout='constrained',gridspec_kw={'width_ratios':[1,1.12]})
for ax in (a,b): grid(ax)
for idx, (policy,label,color) in enumerate([('eligible','Eligible',blue),('unrestricted','Unrestricted',contrast)]):
    n=counts(pol.xs(policy,level='policy').loc[caps],'lookup')
    bars=a.barh(np.arange(3)+(idx-.5)*.32, n, height=.26,color=color, label=label, hatch='////' if idx else None,edgecolor='white',lw=.2)
    a.bar_label(bars,labels=[f'{x:,}' for x in n],padding=2,fontsize=7.1)
a.set_yticks([0,1,2],['Cap 0','Cap 1','Cap 2'])
a.set_ylim(2.45,-.55)
a.set_xlim(0,6850)
a.set_xticks([0,2000,4000,6000])
a.legend(ncol=2,frameon=False,fontsize=7.2,loc='upper center',bbox_to_anchor=(.47,-.14),columnspacing=1)
a.set_title('(a) History lookups per 9,000 invoices',pad=6)
for i,(seed,r) in enumerate(effects.iterrows()):
    color=blue if seed!='all' else '#141a22'
    b.errorbar(r.difference,i,xerr=[[r.difference-r.lower],[r.upper-r.difference]],fmt='D' if seed=='all' else 'o',ms=4 if seed=='all' else 3.4,color=color,capsize=2,lw=1.15)
b.set_yticks(range(7),['Seed '+str(i) for i in range(2301,2307)]+['Pooled'])
b.set_ylim(6.6,-.6)
b.axhline(5.5,color='#9299a0',lw=.55)
b.set_xlim(1.045,1.237)
b.set_xticks([1.05,1.10,1.15,1.20])
b.set_title('(b) Effect of tightening the cap',pad=6)
b.set_xlabel('Paired interaction (INR per invoice)')
finish("effect")

fig,a=plt.subplots(figsize=(3.46,2.05),layout="constrained")
grid(a)
rivals=["simple","always_retry","disagreement","unrestricted"]
labels=["History rule","Always retry","Disagreement","Unrestricted"]
for i,name in enumerate(rivals):
    r=ci.query('scenario=="standard" and seed=="all" and contrast==@target',local_dict={'target':'eligible-'+name}).iloc[0]
    a.errorbar(r.difference,i,xerr=[[r.difference-r.lower],[r.upper-r.difference]],fmt='o',ms=4,color=blue,capsize=2,lw=1.1)
a.set_yticks(range(4),labels)
a.set_ylim(3.65,-.58)
a.set_xlim(-14,10)
a.axvline(0,color='#333333',ls='--',lw=.85,zorder=0)
a.set_xticks([-12,-8,-4,0,4,8])
a.set_xlabel('Eligible minus comparator (INR per invoice)')
a.text(-13.4,3.42,'Comparator higher',ha='left',fontsize=6.6)
a.text(9.85,3.42,'Eligible higher',ha='right',fontsize=6.6)
finish("comparisons")
print('Reconciled all 72 policy means, lookup timing and primary interaction.')
