# When Is Customer History Worth Buying?

[Six-page manuscript](../../paper/planning/main.pdf) · [LaTeX](../../paper/planning/main.tex) · [Study plan](protocol.md) · [Paired results](../../results/planning/paired.csv)

This follow-up reuses the twelve trained ensembles and priors archived at 8b8f91e. No payment service or real customer records enter the study. The new model-based planner solves the fitted model for the main setting. The shifts deliberately violate its assumptions. No change to the production decision service is required.

## Reproduce the comparisons

Work from the repository root or extracted evidence folder. Use a fresh Python 3.14 environment. The reported runs used Python 3.14.3 on Windows with the versions in requirements.txt. Set OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to 1 for the reported configuration. The commands below use fresh output folders and refuse to overwrite an existing study.

```sh
python -m pip install -r research/planning/requirements.txt
python -m pytest -q tests/research/test_planning.py
python -m research.planning.study replay
python -m research.planning.confirmation replay/confirmation
python -m research.planning.check replay
python -m research.reliability.audit results/reliability
```

The audit covers the original 7,776 cells. The study compares the replay of four common policies with the original simulator per invoice, then evaluates new policies. No training libraries for the two tree models are needed for frozen replay. For a completely new fit, use the separate Python 3.12 environment and training procedure in [the original README](../reliability/README.md). The original tree model packages may differ across hosts. Near ties can affect choices.

To rebuild the paper, run `python paper/planning/tables.py` from the root, then `tectonic main.tex` inside paper/planning. The generated tables use the committed results. The original policy table and vector figure come from paper/reliability and ship alongside the source. The original study has its own manuscript. The six-page PDF was built using Tectonic 0.17 and IEEEtran. Different TeX installations and bylines can change pagination.

## What the data means

* **Original** uses the 72,000 earlier invoices, 24,000 per population. These cases generated the first reliability result. The extension replays them without treating them as new observations.
* **Stream** has four targets, 12 fitted models per target and eight batches of 2,000 invoices per fit. The first two batches use the reference law. The target then stays unchanged or switches to late funds, fatigue or the separate balance process. All 768,000 invoices are new. **Post** is a subset of batches 3 through 8. It includes 144,000 invoices per target.
* **Confirmation** uses another 768,000 fresh invoices. The sensitivity analysis followed observation of the first set of false alarms. It reuses the fits, generators and shift sizes. There are 1,536,000 new simulated invoices in total. Do not treat the number of policy replays as the number of customers.
* **Prediction** uses 72,000 separate randomized decision examples. The privileged benchmark knows the synthetic conditional law. Only the conditional scoring task supplies the true profile to the ensemble. Each constant probability uses the corresponding training split. The 0.16906 test-prevalence Brier value is descriptive. Its formula is 0.2155 times 0.7845.

### Implementation

The state in planner.py combines the failed action prefix with a lookup state (unused, spent without reply, low or high). The code solves all 32 public types together. A new signal and the likelihoods of previous failures commute under the fitted static-profile assumption. Buying spends the only attempt even if it returns nothing. Calendar, consent, caps and prices remain fixed for the planner. No planning claim extends to the original variable-cap or delayed-confirmation cases.

The independent mechanism in balance.py uses real-valued funds as a fraction of the debt, persistent deposits, a possible contact-triggered transfer and a separate payment channel. It shares the invoice interface and eligibility rules, but does not sample outcomes from the original equations. Parameters were chosen for a synthetic stress test by the same project, with no claim of external or third-party validation.

In study.py the monitor sees the selected policy's actual day-zero outcome and public forecast from a completed batch. It chooses the next policy before seeing the next batch. It never receives a world label or unobserved counterfactual. Confirmation requires two consecutive exceedances, with the single-warning policy as a matched comparator. A stationary alarm in batch 8 counts toward alarm frequency even if it cannot change later decisions. Scores use the 13.277 heuristic, with no claim about sequential type-I error.

### Results files

* paired.csv subtracts the right policy from the left within each refit. Intervals use the 12 paired differences and the two-sided Student critical value with 11 degrees of freedom. The analysis is exploratory with no multiplicity correction.
* In means.csv, replicates.csv and batches.csv, utility and net are INR per initial invoice. Paid and reads are fractions. Reminders and retries are mean counts. Each batch records the arm selected before feedback. Eligible denotes nominal. Reliable denotes one-step pricing with known service errors. Plan_never disables information access for the same planner. Adaptive switches to never. Adaptive_retry switches to plain retry.
* alarms.csv records monitoring up to and including the first alarm. confirmation/events.csv records all batches, including post-alarm decisions. The alarm field is zero before detection and gives the first trigger batch thereafter.
* scores.csv contains per-fit conditional metrics. prediction.csv reports their arithmetic means. The Brier reduction in the paper is a paired difference between the training-rate and ensemble losses.

## Comparison with existing work

| Related work | Question in that work | Difference evaluated here |
| --- | --- | --- |
| [Piskorz et al., AISTATS 2025](https://proceedings.mlr.press/v258/piskorz25a.html) | Feature acquisition for treatment choice | A paid response label can be absent or wrong. A rolling retry limit changes which actions the label can inform. |
| [Li and Oliva, AISTATS 2025](https://proceedings.mlr.press/v258/li25h.html) | Learning to balance information cost and decision reward | The small state space permits exact induction and a matched no-read planner. |
| [Krale et al., ICAPS 2023](https://doi.org/10.1609/icaps.v33i1.27197) | Active measurement after the control decision | The noisy observation precedes the action and can be purchased once. |
| [Myers and Price, Adyen 2020](https://www.adyen.com/knowledge-hub/rescuing-failed-subscription-payments-using-contextual-multi-armed-bandits) | Contextual bandits for retry timing | Fixed dates let policies wait and preserve retries for later opportunities. This is an industry account. |
| [Singhal et al., repository manuscript](https://consensus.app/papers/singhal-khandelwal-mandateguard-a-policygoverned-agentic-ai-framework/w:24ad142a-eb83-440b-a28c-337c5551899d/) | A separate layer checks authorization | Matched arms share permissions. We vary acquisition, planning horizon and monitoring. |

The table compares questions. No score in this study is a head-to-head benchmark against those external systems.

Before submission, confirm the byline in authors.tex and check the selected venue's anonymity, prior public disclosure, page count, AI disclosure and artifact rules. This repository can identify the team. All authors should review the methods, results, citations and AI acknowledgment. No acceptance decision or formal similarity check is implied.

