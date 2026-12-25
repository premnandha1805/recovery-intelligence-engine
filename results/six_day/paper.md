# When Is Payment History Worth Fetching?
## A simulation study of subscription recovery under retry and contact limits

*Research pilot · First manuscript draft*

### Abstract

A reminder cap can remove the action that made a history lookup valuable. We compared seven recovery policies on 3,000 synthetic failed renewals, following each invoice to payment, stop or expiry. At a one-reminder limit and a ₹2 read fee, pricing history over eligible actions yielded ₹3.58 more per initial invoice than a development-tuned uncertainty trigger (paired 95% bootstrap interval −₹4.47 to +₹13.84). This comparison was inconclusive. The trigger made no reads. Relative to pricing all actions, eligibility-aware pricing reduced reads from 915 to 844 with a net difference of just ₹0.051 per invoice. A simple history rule had the highest observed mean. These estimates depend on simulated responses and fixed fitted models. [Table I](test/analysis/primary.csv) and [paired estimates](test/analysis/intervals.csv) give the underlying results.

### I. Introduction

A subscription renewal fails. The merchant can wait for passive settlement, retry the charge or retry with a reminder. Once the customer has received the permitted number of reminders, learning how earlier reminders performed may have little value. Yet history could still change the choice between waiting and retrying. The decision depends on which alternatives remain available and how much a read costs.

We evaluate that distinction at two levels. The router estimates the immediate value of a read. The evaluator follows the resulting sequence of actions and charges to measure value across the entire invoice. A control changes only the alternatives included in the read calculation.

### II. Related work

Piskorz et al. [1] examine feature acquisition for treatment assignment, where useful information depends on differences between treatments. Zhao and Harinen [2] incorporate treatment-specific costs into uplift modeling. Our pilot prices both an optional observation and the executed action. Ji and Shafieezadeh [3] study estimation uncertainty in treatment assignment. Our comparator uses a simpler signal, the gap between two estimated monetary values. That gap does not quantify statistical uncertainty.

Park and Duman [4] consider churn alongside collection outcomes. Przybyłek et al. [5] describe a sequential debt collection system. Here the horizon is a single subscription invoice and contact burden is measured directly. FinalityBench [6] examines conflicting financial status information, while Singh et al. [7] consider risks across recovery plans. This simulation begins with a confirmed failure and checks each transition. It cannot resolve ambiguous real-world payment finality or certify future safety.

### III. Method

**State and history.** The simulator reuses the repository's customer archetypes and payment methods. A customer has zero to six earlier synthetic billing periods, spaced 30 days apart. Each starts with a failure. We sample uniformly from permitted actions at each decision, storing the date, executed action, assignment probability and result. A bounded read examines only this customer's prior combined retry and reminder steps. The result is *none* if there were no such steps, *high* if at least half ended in payment and *low* otherwise. This association does not identify the reminder's causal effect.

**Models.** A multinomial logistic regression estimates the probability of each history category given visible state. Separate logistic regressions estimate payment probabilities for waiting, retrying and retrying with a reminder. Inputs include amount, payment method, failure reason, step, prior cycle summaries and intervention counts. Only the action models receive the optional category. Scaling and categorical encoding use training data alone. Identifiers, simulator probabilities and response scores are excluded. The [manifest](test/manifest.json) records features, class counts and development Brier scores.

**Read decision.** Write the eligible set as A, the predicted history weights as w and the value of action a under history h as V(h,a) = amount × predicted payment probability − action cost. The estimated gain is

$$
G(A) = \sum_h w_h \max_{a\in A} V(h,a)
       - \max_{a\in A}\sum_h w_h V(h,a).
$$

The proposed policy reads when G exceeds the fee. The unrestricted control substitutes all three candidate actions only inside G. Both choose among eligible actions and break value ties by lower cost. A successful read is cached for the invoice. A timeout consumes the fee and the single attempt, leaving the weighted choice in effect. The execution guard rechecks permission before the simulator applies costs and samples settlement. A payment closes the invoice immediately. This one-step gain omits future opportunities, including reuse of the cached answer.

### IV. Experiments

The [frozen protocol](../../research/frozen.json) and [run manifest](test/manifest.json) specify 1,000 customers per seed. We used seeds 1101–1103 for training, 1201–1202 for development and 1301–1303 for testing. Each customer contributes one evaluated invoice. An independent synthetic consent draw has probability 0.9. We use the repository's plan prices, reason frequencies and private recovery tendencies. The simulator adds reason and step modifiers, subtracts 0.03 per earlier unpaid cycle up to 0.40, adds Gaussian shocks and clips probabilities to [0.01, 0.99]. Matching seed, customer, cycle and step gives policies the same shocks and settlement draw. See the [transition code](../../research/environment.py) and [population generator](../../research/history.py).

Decisions occur on days 0, 2, 7 and 14. A retry costs ₹5 and a retry with a reminder costs ₹15. Both use one retry and one intervention. Waiting and stopping are free. Limits are three retries, two interventions in the preceding open seven-day window and a stop after three consecutive failed prior cycles. Reminders require consent and remaining allowance. Unpaid invoices expire after the final decision. See [eligibility](../../research/actions.py) and [shared limits](../../policy/limits.py).

Controls include always retry when permitted, a rule that reads at the first reminder opportunity and sends reminders for high history, and the same models with never, always, uncertainty-triggered or unrestricted-gain reads. The simple rule otherwise retries if permitted, then waits. Development selected the gap threshold maximizing mean net value, breaking ties toward smaller thresholds. The [eight candidate scores](tuning.json) selected ₹0, allowing a read only at an exact tie.

The primary contrast is proposed minus uncertainty under one reminder, a ₹2 fee and available history. Secondary conditions cross caps of 0, 1 and 2 with fees of ₹0, ₹2 and ₹10. A tenth condition gives each customer a seeded 20% probability of read failure at the primary settings. All prices and outage rates are assumptions.

Net value equals unique settlement credit less executed intervention and lookup charges, including failed reads. Unpaid, stopped and expired invoices remain in the denominator. We resampled paired customers with replacement within each seed for 2,000 replicates and used the 2.5th and 97.5th percentiles. The [analysis record](test/analysis/analysis.json) gives the random seed. Secondary intervals are descriptive, without multiplicity adjustment.

### V. Findings

**Primary contrast.** The mean paired difference was +₹3.58 per invoice (95% interval −₹4.47 to +₹13.84). The data support neither a clear improvement nor an equivalence claim. The uncertainty trigger made no reads and matched the never-fetch policy. Seed-specific differences were +₹2.37 [−₹13.49, +₹18.68], +₹3.98 [−₹10.43, +₹27.36] and +₹4.40 [−₹4.83, +₹16.43] in seed order. See [cap1_fee2, uncertainty](test/analysis/intervals.csv).

**Table I.** [Primary results](test/analysis/primary.csv). Means per initially failed invoice except payment percentage and total violations. Fees include both action and read charges.

| Policy | Net ₹ | Paid % | Reminders | Retries | Paid reads | Fees ₹ | Violations |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always retry | 1,645.16 | 79.07 | 0.000 | 1.516 | 0.000 | 7.58 | 0 |
| Simple history rule | 1,657.21 | 79.83 | 0.370 | 1.500 | 0.831 | 12.86 | 0 |
| Never fetch | 1,640.85 | 79.07 | 0.434 | 1.525 | 0.000 | 11.96 | 0 |
| Always fetch | 1,643.07 | 79.00 | 0.443 | 1.516 | 0.929 | 13.87 | 0 |
| Uncertainty | 1,640.85 | 79.07 | 0.434 | 1.525 | 0.000 | 11.96 | 0 |
| Unrestricted gain | 1,644.38 | 79.07 | 0.441 | 1.516 | 0.305 | 12.60 | 0 |
| Eligible gain | 1,644.43 | 79.07 | 0.441 | 1.516 | 0.281 | 12.55 | 0 |

The simple rule had the highest observed net value. Eligible gain trailed it by ₹12.78 [−₹26.46, +₹0.19] and trailed always retry by ₹0.73 [−₹11.16, +₹10.54]. Against unrestricted gain, it saved 71 reads over 3,000 invoices and gained ₹0.051 [₹0.038, ₹0.063] per invoice. Both gain policies sent 1,322 reminders. Only 324 of the proposed policy's 844 reads changed the immediate choice. A later use of a cached answer can still matter. Counts derive from the [primary means](test/analysis/primary.csv) multiplied by invoice count. Intervals come from [pooled primary contrasts](test/analysis/intervals.csv).

![Paired net differences for each reminder cap and fee](test/analysis/value.png)

**Fig. 1.** Differences in net value per invoice. With reminders prohibited and a ₹2 fee, eligible gain used 277 reads against 916 for unrestricted gain. The gap in value was +₹1.63 [₹0.42, ₹3.37], while the contrast against uncertainty was −₹0.83 [−₹3.49, ₹1.18]. Caps of one and two gave identical mean contrasts in this sample. [Scenario means](test/analysis/policies.csv) and [paired differences](test/analysis/intervals.csv).

![Paid history reads and reminders per initial invoice](test/analysis/burden.png)

**Fig. 2.** Customer contact and read burden at the primary cap and fee. In the outage condition, 171 of 844 proposed reads failed and were charged. The difference against uncertainty was +₹2.68 [−₹5.30, ₹12.84]. See the outage rows in [policy outcomes](test/analysis/policies.csv) and [intervals](test/analysis/intervals.csv).

**Two decisions.** On [invoice 1301-cust_000003](test/analysis/changed.csv), an estimated gain of ₹3.31 justified a read. No prior combined action was found. The proposed policy switched from a combined action to retry alone and settled for ₹2,992 net. On [invoice 1301-cust_000001](test/analysis/skipped.csv), estimated gain was ₹0.03. The policy skipped the read, used the combined action and settled for ₹784 net. These examples illustrate decisions, without establishing what caused either payment.

**Safety.** The [audit](test/safety.json) covers 365,948 decisions across 210,000 policy-invoice runs. No proposal was rejected in these runs and no executed cap violation, duplicate credit or repeated lookup was detected. Deliberately blocked proposals are covered by [regression tests](../../tests/research/test_environment.py).

### VI. Limitations

Responses reflect the simulator's customer mixture and repeated failed renewals. The history category compresses sparse outcomes and ignores the timing of earlier contacts. Consent is fixed, fees are simplified, escalation is excluded and only one lookup is permitted. The schedule rarely stresses the rolling window. The chosen threshold leaves the primary comparator inactive, which limits conclusions about uncertainty-triggered acquisition more broadly. Bootstrap intervals condition on the trained models, threshold and simulator. We studied no live customers. A future replication should vary the response process and assess thresholds on new development and holdout populations.

### Acknowledgment and AI disclosure

OpenAI ChatGPT (Codex) implemented the simulation, ran the tests and analysis, generated both figures and drafted the abstract, Sections I–VI and references from the supplied study plan and linked sources. This working draft awaits author review, venue formatting and verification of disclosure requirements.

### References

1. J. Piskorz et al., [Active Feature Acquisition for Personalised Treatment Assignment](https://proceedings.mlr.press/v258/piskorz25a.html), AISTATS, 2025.
2. Z. Zhao and T. Harinen, [Uplift Modeling for Multiple Treatments with Cost Optimization](https://arxiv.org/abs/1908.05372), IEEE DSAA, 2019. Author manuscript.
3. Y. Ji and A. Shafieezadeh, [Robust treatment assignment with uncertainty-aware causal forests](https://www.sciencedirect.com/science/article/pii/S0957417425041934), Expert Systems with Applications, 2026.
4. M. Park and E. Duman, [Optimizing collection processes using conservative Q-learning](https://www.sciencedirect.com/science/article/pii/S0957417425042083), Expert Systems with Applications, 2026.
5. M. Przybyłek et al., [Towards a smart debt collection system](https://doi.org/10.1186/s40537-025-01252-0), Journal of Big Data, 2025.
6. A. Sharma, [FinalityBench](https://arxiv.org/abs/2609.04706), arXiv preprint, 2026.
7. V. Singh et al., [Policy-Constrained Causal Repair for Tool-Using Agents](https://arxiv.org/abs/2612.00565), arXiv preprint, 2026.
