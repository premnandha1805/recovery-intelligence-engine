# When is a payment record worth buying?

[IEEE manuscript](../../paper/reliability/recovery.pdf) · [Design recorded before evaluation](protocol.md) · [Policy means](../../results/reliability/means.csv) · [Paired intervals](../../results/reliability/paired.csv) · [Forecast scores](../../results/reliability/predictions.csv)

All records are synthetic. This is a separate offline study. The original sequential experiment, its published files and the live decision service are unchanged. No financial endpoint or LLM is required.

The main estimate was +INR 7.43 per initial invoice relative to a nominal rule that treats history as certain and exact. The 95% interval across independent refits was [3.67, 11.19]. The reliable rule purchased fewer records but sent more reminders. It lost to a never-read policy by INR 6.13 and 10.93 in two shifted populations. These results do not support deploying the fitted policies.

## Reproduce the evaluation

Use Linux and Python 3.12. The study used 3.12.14 with a separate research environment. Run from the repository root with a fresh output directory. If retraining is unnecessary, the audit only needs the saved tables and the original research dependency lock.

```bash
python3.12 -m venv .venv-study
source .venv-study/bin/activate
python -m pip install -r research/reliability/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/research
python -m research.reliability.audit results/reliability

out=$(mktemp -d)/replication
python -m research.reliability.benchmark "$out"
python -m research.reliability.audit "$out"
python -m research.reliability.ablation "$out"
python -m research.reliability.sensitivity "$out"
diff -qr results/reliability "$out"
```

Floating point and tree-library differences across hosts can affect last digits or near ties. Document any discrepancies. The benchmark refuses to replace an existing output folder. Use a copy for exploring changes. The two secondary scripts regenerate their own CSVs in the specified directory.

## Interpretation

* Each of 12 independent runs uses new training, calibration, prediction and invoice samples. A common risk stratum and binary historical profile define synthetic response. Each fitted model uses the same three test populations. Day-level outcome draws are shared by policy within a population. The original four-day study used a different generator, feature set and training sample. Do not compare its accuracy directly to this experiment.
* The three payment laws, independent splits and model fits are in fit.py. The response profile is sampled directly. The training labels use random interventions on isolated synthetic opportunities. Real deployments would need earlier-cycle feature construction, confounding checks and evidence that the model transports.
* policy.py prices a single observation using public beliefs. Only simulate.py can access true outcomes. Each failed, missing or successful read exhausts the budget. The same invoice can never receive more than one credit. A pending confirmation blocks decisions until resolution. Final accounting follows the last active attempt through confirmation. No interest, retries after day 14 or reversals are modeled.
* The main scenario permits one reminder at a lookup fee of INR 8. Timeout is 30%, missingness given a timely response is 10%, and symmetric misclassification is 20%. The reminder burden costs INR 5 times the squared contact count. Retention stress applies a hypothetical 3% attrition hazard per contact to INR 500. These are experiment assumptions, not merchant estimates.
* Utility equals credit less action expenses, paid information and both assumed penalties. The paired CSV reports reliable minus the indicated policy, two-sided Student intervals on the twelve paired means and positive-refit counts. No multiplicity correction was used for secondary tests. The 15,552,000 trajectories represent 72,000 distinct synthetic invoices. Repeated trajectories are not independent observations.

## Evidence files

* fits.json stores non-executable prior and conditional probability tables for deterministic replay. Its forecast axes are public stratum, historical category, day (0, 1, 2, 3, 5, 7, 14) and action (wait, retry, combined).
* scores.csv records each model and refit before and after calibration. predictions.csv averages these metrics. The ensemble averages calibrated probabilities. No estimator was selected using the test set.
* replicates.csv contains 7,776 policy means over 2,000 invoices each. means.csv averages refits. The main scenario includes each component model. Other scenarios use the ensemble.
* In means.csv, held counts scheduled dates pending confirmation and binding counts otherwise actionable dates blocked by the rolling limit. The errors column counts flipped replies per invoice. The failures column counts fee-bearing timeouts or missing records per invoice.
* factorial.csv and decomposition.csv separate changes to purchasing and interpretation. assumptions.csv and sensitivity.csv vary the perceived error with actual error fixed at 20%. Both analyses followed inspection of the main results. Their exploratory trajectories are excluded from the main count.
* The audit replays the archived predictions, reconstructs permissions and payment accounting from events, and checks the published arm means and paired tables. It shares the simulator and does not independently validate the response laws.

## Manuscript

Use TeX Live with IEEEtran 1.8b, booktabs, cite, amsmath, amssymb, graphicx and hyperref.

```bash
python paper/reliability/figures.py
(cd paper/reliability && pdflatex -halt-on-error main.tex && pdflatex -halt-on-error main.tex)
```

The reviewer copy is anonymous. Enter the six agreed authors in authors.tex only when confirmed. Check the chosen venue's page limits, anonymous-review rules, public repository policy and AI disclosure. All authors should verify the work and citations, arrange institutional similarity screening, and approve submission. Never upload customer records into this public repository.
