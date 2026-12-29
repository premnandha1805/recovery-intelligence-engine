# Planning follow-up: analysis plan

This is an internal, exploratory follow-up. The original findings, forecast accuracy
and class balance were known before this document. No external preregistration.
Freeze the fitted ensembles and priors from commit 8b8f91e. Use the main setting
only (fixed consent and cap, 6 dates, immediate confirmation). Preserve the old files.

1. Reconstruct the original scoring samples. Compare 0.5 accuracy, Brier loss and
   sensitivity with a training-rate constant and a privileged true-law benchmark.
   Show the pooled test prevalence only as a descriptive sanity check.
2. Solve the finite-horizon problem exactly under each fitted two-profile model,
   with and without an optional noisy purchase. Check against the earlier one-step
   controllers on the original matched populations. Report all signs.
3. Test a separate generator with persistent cash balances, top-ups and payment
   attempts, without using the fitted response laws to create outcomes. This is
   synthetic robustness testing, not independent authorship or external field data.
4. Evaluate new streams of 8 non-overlapping completed batches of 2,000 invoices per
   refit. Batches 1 and 2 follow the reference law. From batch 3 run either reference,
   late funds, fatigue or the balance simulator. Start with the reliable one-step
   policy. Once the sum of squared day-zero settlement residuals by stratum,
   each divided (after squaring) by summed Bernoulli variance, exceeds 13.277,
   disable lookups beginning with the next batch. Use only observed outcomes,
   without population labels or counterfactual feedback. Compare the same switch
   to retry only as a sensitivity check. This heuristic threshold is fixed and is
   not a sequential significance test. Report stationary alarms, detection timing
   and costs including delays. No tuning on these streams.
5. Estimate paired differences in adjusted utility per initial invoice, settlement,
   contact and purchase rates. Use descriptive two-sided 95% t intervals on 12
   refit-level contrasts, with no multiple-comparison correction. Keep entire streams
   together. Primary follow-up comparisons: full planner vs one-step reliable,
   planner vs planner without lookup, and adaptive vs static reliable. Also report
   never and simple retry. Distinguish reused invoices from fresh draws.

