# Six-day recovery study

[Draft](../results/six_day/paper.md) · [Primary table](../results/six_day/test/analysis/primary.csv) · [All scenarios](../results/six_day/test/analysis/policies.csv) · [Intervals](../results/six_day/test/analysis/intervals.csv) · [Safety](../results/six_day/test/safety.json) · [Test output](../results/six_day/tests.txt)

The unit is a confirmed failed renewal. All data and prices are synthetic. No API keys, payment service, database or LLM calls are used. The primary difference was +₹3.58 per invoice (95% paired interval −₹4.47 to +₹13.84). The uncertainty trigger selected on development data never fetched in the test set. The simple history rule had the highest mean. See the draft for assumptions and limitations.

## Six-day completion record

All six stages are included on the sequential-history branch. The [follow-up](sequential/README.md) uses a different population and primary comparison.

| Plan | Implementation | Evidence |
|---|---|---|
| 1. Baseline and retry cap | [Shared limits](../policy/limits.py) and [guard tests](../decision_engine/test_guardrails.py) | [Original and rerun hashes](../results/six_day/baseline/verification.txt) |
| 2. Invoice simulation | [Transitions and replay](environment.py) | [Settlement, expiry and cost tests](../tests/research/test_environment.py) |
| 3. History and fitting | [Dated events](history.py) and [models](train.py) | [Split tests](../tests/research/test_history.py) and [training results](../results/six_day/test/manifest.json) |
| 4. Value of history | [Action pricing and caching](router.py) | [Fee, permission and outage tests](../tests/research/test_router.py) |
| 5. Frozen evaluation | [Seven policies and ten scenarios](run.py) | [Frozen settings](frozen.json), [protocol tests](../tests/research/test_protocol.py) and [ledger checks](../results/six_day/test/safety.json) |
| 6. Paired analysis | [Resampling and plots](analyze.py) | [Draft with figures](../results/six_day/paper.md), [intervals](../results/six_day/test/analysis/intervals.csv) and [case traces](../results/six_day/test/analysis/) |

The replication used a clean checkout of a1a0d4c on Linux. It reproduced the pinned Day 1 report, model bytes, development scores, threshold and all eight analysis files. The additional Day 5 validation rechecks the winning threshold against saved scores before reading any test invoice. It leaves the policy, data and primary comparison unchanged.

## Setup

Run from the repository root on the research branch. These commands use Bash and Python 3.12. The isolated [study lock](environment-lock.txt) uses the audit versions of NumPy, pandas and scikit-learn. The application requirements have different pins. The recorded run used Linux, Python 3.12.14 and single-threaded BLAS. On Windows PowerShell use the virtual environment's Scripts directory and set the two thread environment variables to 1.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r research/environment-lock.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

## 1. Reproduce the historical comparison

Use a separate checkout because the old generators overwrite tracked data. The baseline is an attempt-level expected-value report. Never pool it with the simulated settlements below. [Hashes and counts](../results/six_day/baseline/verification.txt) match the pinned original. The direct guard regression is documented [before](../results/six_day/baseline/before.txt) and [after](../results/six_day/baseline/after.txt) the shared retry fix.

```bash
git worktree add --detach ../rie-baseline aa20d535b678e4f6a82bfa501f87f509dd18eccb
(
  set -e
  cd ../rie-baseline
  csv=ml/evaluation/rule_based_v2_comparison_summary.csv
  cp "$csv" original.csv
  python -m simulator.generate --seed 42
  python -m ml.generate_causal_training_data --seed 2024
  python -m simulator.generate --seed 777 --out ml/evaluation/seed777_data
  python -m simulator.generate --seed 555 --out ml/evaluation/seed555_data
  python -m ml.evaluation.run_v2_comparison
  cmp original.csv "$csv"
)
python -m pytest decision_engine/test_guardrails.py -q
```

## 2. Check transitions

```bash
python -m pytest tests/research/test_environment.py -q
```

[Actions](actions.py) share limits with the service. The [environment](environment.py) draws a private outcome per seed, customer, invoice and step. An environment owns one invoice and its in-memory replay ledger. Completed traces are streamed into compressed CSVs. Replaying a version returns its row. This does not implement durable idempotency for a payment gateway.

## 3. Generate events and fit models

```bash
python -m pytest tests/research/test_history.py -q
python -m research.train --config research/dev.json
```

Use a fresh checkout for full regeneration. Models, dated events and randomized assignment logs go to the untracked results/six_day/models directory. Training and development use a reminder allowance of two for randomized data generation. The evaluated cap varies by scenario. The [manifest](../results/six_day/test/manifest.json) records the model hash, feature list, class counts, Brier scores and package list. Model files are local joblib artifacts. Only load models you trained or trust.

## 4. Check the router

```bash
python -m pytest -q tests/research decision_engine/test_guardrails.py decision_engine/test_graph.py decision_engine/test_validation_6e.py
```

The [router](router.py) receives state, predictions and a read-only callback. All model policies use the same three predicted history scenarios. The unrestricted comparator changes only the set used to price the lookup. A failed read is charged once. The synthetic outage uses the same customer draw across policies.

## 5. Select and freeze on development data

```bash
python -m research.run --config research/dev.json --split dev
diff -u research/frozen.json results/six_day/dev/selected.json
python -m research.run --config research/frozen.json --split test --output results/six_day/replica
```

The original test ran without the output override, recording commit 11e3785 in the manifest. This branch includes the resulting test summaries, so use the fresh replica path above. Output directories must be new. Incomplete runs remain available for inspection. If a platform changes the model bytes, check the lock, development scores, hashes and thread settings first. To label a separate replication, pass both `--config results/six_day/dev/selected.json` and `--development results/six_day/dev` with a fresh output directory. This path checks the development manifest, scenario coverage and scores and records their selection and score hashes. The default test path verifies the published lock against the committed development scores. Do not tune against test outcomes. Changes after inspection require fresh holdout seeds or an exploratory label.

The [development scores](../results/six_day/tuning.json) select the highest net return at the primary setting, preferring the smallest threshold on ties. The [frozen config](frozen.json) fixes that threshold, model hash, grid, seeds and primary contrast. Raw compressed ledgers and serialized models stay outside Git. The accompanying evidence archive includes them.

## 6. Analyze and inspect

```bash
python -m research.analyze --input results/six_day/replica --bootstrap 2000
diff -qr results/six_day/test/analysis results/six_day/replica/analysis
```

With the original evidence archive extracted at the repository root, skip training and simulation. Use a fresh analysis destination.

```bash
python -m research.analyze --input results/six_day/test --bootstrap 2000 --output results/six_day/recheck
```

Each scenario file contains the full starting state, proposed and executed actions, prices and outcomes. The ledger key is run, policy, seed, customer, cycle and step. Here run names identify scenarios within a split. The analysis checks file hashes, matched invoice IDs, fee arithmetic and totals. Policy columns are means per initial invoice except invoices, blocked and violations, which are counts. Settled is a fraction. Lookup counts attempts, paid_reads counts positive charges, failed_reads counts unavailable calls and changed counts immediate action switches on a read. See the [changed](../results/six_day/test/analysis/changed.csv) and [skipped](../results/six_day/test/analysis/skipped.csv) cases. Paired intervals condition on the fitted models and simulator.
