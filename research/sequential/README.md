# When is payment history worth fetching?

[Paper](../../paper/recovery.pdf) · [Protocol](protocol.md) · [Development and model lock](lock.json) · [All policies](../../results/followup/policies.csv) · [Intervals](../../results/followup/intervals.csv) · [Paired counts](../../results/followup/discordance.csv) · [Audit](../../results/followup/audit.json)

The follow-up holds the execution guard fixed and changes which actions enter the expected value of a history lookup. A four-step planner also tests whether to wait for another failure before spending a one-use lookup. All customers, prices and payments are simulated. Running the study needs no API keys or network after installation.

**Main result.** With reminders prohibited, pricing eligible actions saved ₹1.148 per invoice versus pricing every action. With one reminder it saved ₹0.013. The paired difference was ₹1.135 [1.114, 1.156] across 9,000 held-out customers. The same invoices settled under these two policies. Savings came from fees. The simple rule had the highest observed mean under one reminder. Its lead over eligible pricing was inconclusive. These results do not justify switching the deployed model.

## 1. Set up a clean checkout

Use Linux and Python 3.12 (recorded run 3.12.14). Use a separate environment for the service. The repositories of Python packages and compiled math libraries can change the serialized model bytes.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r research/environment-lock.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/research
```

## 2. Refit and evaluate

Run from the Git root. The first command reconstructs the frozen [pilot](../README.md) for the predictive comparison. Skip it if its verified model is already present. The next command fits three models on new seeds and selects by development Brier loss. The benchmark refuses altered inputs, mismatching model hashes and existing output folders. Use fresh output paths for further runs. Only load trusted local joblib files. If hashes differ, check Python and native dependencies and record the new model as a separate experiment. Keep the original lock unchanged.

```bash
python -m research.train --config research/dev.json
python -m research.sequential.fit
cmp research/sequential/lock.json results/sequential/training/selection.json
python -m research.sequential.benchmark --split dev
python -m research.sequential.benchmark --split test
```

The test protocol was frozen at revision e8963d0. The follow-up used new customers after observing the pilot. This was an internal lock. The paired invoice counts in Table III and the lookup timing analysis are exploratory.

## 3. Verify the ledger and summaries

To recheck the supplied evidence archive directly, extract its results/sequential/test directory at the repository root and skip step 2. The report validates per-seed SHA-256 hashes and rechecks terminal state, charge, consent, retry, cache, contact and pairing invariants. It does not deserialize model files.

```bash
python -m research.sequential.report --input results/sequential/test --output results/sequential/recheck
for file in policies.csv predictive.csv predictive_by_seed.csv intervals.csv discordance.csv study.json
do
  cmp "results/sequential/recheck/$file" "results/followup/$file" || exit 1
done
cmp results/followup/study.json frontend/src/data/study.json
```

Run revision and compressed file timestamps can change the manifest and raw hashes on a fresh simulation. For the original supplied ledgers, compare the entire report with `diff -qr results/followup results/sequential/recheck`.

- [Design](design.json) records samples, seed families, fee, contact allowance and stress conditions. Only the primary interaction was designated for inference. Other intervals are descriptive.
- [Conditional forecasts](../../results/followup/predictive.csv) use 16,458 randomized steps and average per-seed metrics equally. A 0.5 cutoff defines accuracy. The [per-seed file](../../results/followup/predictive_by_seed.csv) also includes counts.
- Each row in the ledger is one reached decision. Group by seed, customer, cycle, scenario (`run`) and policy. Subtract both fees from credit and sum over steps before pairing. All 648,000 trajectories share 9,000 customers. Only these customers are resampling units within seed.
- The trace examples show a [delayed lookup](../../results/followup/postponed.csv), [action change](../../results/followup/changed.csv), [skip](../../results/followup/skipped.csv) and [outage](../../results/followup/timeout.csv). The planner columns are counterfactual diagnostics computed before any optional read. The cached profile governs informed actions.
- The comparison tab bundles the audited study.json at build time. Refresh it from a reviewed test report only.

## 4. Build the manuscript

Install TeX Live with IEEEtran 1.8b, TikZ, booktabs, cite and hyperref. The seven-page draft follows the organization of [Zhao and Harinen, IEEE DSAA 2019](https://doi.org/10.1109/DSAA.2019.00057). The figures script checks Tables III through V and rebuilds the vector plots from the archived results. The six byline slots in paper/authors.tex are disabled until authorship is confirmed.

To refresh the optional lookup timing summaries in paper/ from the original six compressed test ledgers, run `python paper/timing.py results/sequential/test`. This step requires hashes matching results/followup/audit.json. The checked-in summaries suffice for a normal build.

```bash
python paper/figures.py
(cd paper && pdflatex -halt-on-error recovery.tex && pdflatex -halt-on-error recovery.tex)
```

This anonymous conference draft includes an AI disclosure. Before submission the authors should verify the references and results, check similarity through an institutional service, supply authorship and disclosures as the venue requires, and check the venue's scope and anonymization rules. The evidence covers a synthetic simulator and cannot establish live merchant performance.

## 5. Check application boundaries

The dashboard sends payment status and a complete bundle of `contact_consent`, `reminders_sent` and `reminder_cap` in features. Consent defaults to false. Pending payment requires confirmation from an upstream source before retry. The service blocks active recommendations while pending. For compatibility legacy callers omitting all three contact fields retain their prior behavior. Supply the complete bundle in any integration that needs consent checks. Partial bundles fail validation. The simulator's idempotent replay is scoped to a single in-memory invoice. No gateway executes a real payment here.

Run full service regression in the repository CI environment with PostgreSQL 17 and the application requirements. For the web UI use Node.js 22 and Python Playwright with Chromium. The browser check intercepts requests and exercises the built files at three widths.

```bash
(cd backend && npm ci && npm test && npm run build)
(cd frontend && npm ci && npm run build)
python -m pip install playwright
python -m playwright install chromium
python frontend/smoke_study.py
```
