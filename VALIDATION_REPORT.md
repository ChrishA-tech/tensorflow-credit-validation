# Credit-risk model validation report

## Decision

Retain logistic regression as the research benchmark. The TensorFlow challenger’s AUC confidence interval spans zero, and its Brier score is slightly worse. The exercise uses historical benchmark data and supports model comparison for research.

## Design and challenge

- **Purpose and outcome.** Rank the historical German Credit benchmark’s binary bad-credit labels. The dataset has 1,000 observations and a 30% bad-credit rate.
- **Partition.** Use a seeded, stratified split of 560 training, 140 tuning and 300 holdout cases. Fit preprocessing on training rows. Standardise numeric fields and one-hot encode categorical fields, handling unseen categories. Both models exclude explicit age, personal-status/sex and foreign-worker fields. Other fields may act as proxies.
- **Development.** Compare regularised logistic regression and a TensorFlow/Keras network with one 16-unit hidden layer, L2 regularisation and early stopping on tuning loss. The best tuning epoch was eight. Both models are fixed before the holdout evaluation.
- **Performance.** At 300 held-out cases, logistic/TensorFlow ROC AUC was 0.7929/0.7913, average precision 0.6371/0.6193 and Brier score 0.1608/0.1625. The case-paired bootstrap preserves class counts and prediction pairing. Its AUC interval describes sampling uncertainty conditional on the fitted models and this holdout design.
- **Calibration.** The highest score bin held only 12 logistic predictions and five TensorFlow predictions. The TensorFlow bin’s 82.6% average score versus 100% observed is too sparse for a reliable tail-calibration conclusion.
- **Explainability.** Across ten permutations per raw feature, permuting checking-account status reduced challenger AUC by 0.082 on average and permuting duration reduced it by 0.049. The estimates describe global model dependence on this holdout. Correlated inputs can redistribute importance and permutations can produce unusual feature combinations.
- **Input sensitivity.** Increasing loan amount by 20% while fixing other inputs moved mean logistic and TensorFlow scores by +1.13 and +0.25 percentage points. The 95th percentile absolute changes were 3.88 and 1.89 points. This perturbation measures model response to a stylised input change. Real applicants’ term, instalment rate and loan amount may change together.

The promotion rule requires the lower bound of the paired AUC interval to exceed zero and the challenger’s Brier score to be no worse than the benchmark’s. Promotion would trigger further validation. A higher tuning-set AUC alone cannot satisfy the rule.

## Risks and proposed mitigants

| Finding | Implication | Proposed mitigant |
|---|---|---|
| Historical benchmark with no usable time split or verified default horizon | Prospective UK lending performance and absolute default calibration are unknown | Establish a defined outcome horizon and independently validate on recent out-of-time data from the intended population |
| Small holdout and sparse high-score calibration bins | Tail error and subgroup performance estimates are imprecise | Plan validation sample sizes by cohort and review uncertainty before using scores for decisions |
| Possible proxies and selection effects | Removing explicit demographic fields cannot establish equitable performance | Review feature provenance, assess subgroup outcomes with appropriate permissions and evaluate applicant selection effects |
| Both development and validation are part of the same portfolio project | The scoring separation supports reproducibility. Formal independence requires a separate reviewer with authority to challenge the model | Have another reviewer rerun the package, question assumptions and record findings and their disposition |

## PRA SS1/23 mapping

The PRA’s five principles cover model identification and risk classification, governance, development and use, independent validation, and risk mitigants. Applied here, the principles help frame the model’s intended use, the evidence needed to challenge it, and the decision to keep the simpler benchmark given uncertainty.

| Principle | Portfolio exercise |
|---|---|
| 1. Model identification and model risk classification | Record model purpose, intended population, inputs and use limits. Recognise that a live lending decision would carry materially higher risk. |
| 2. Governance | Record the promotion rule and decision. In a bank, designate a model owner, independent validator and decision authority, with escalation for unresolved findings. |
| 3. Model development, implementation and use | Document the target, data lineage, split, preprocessing, model design and evaluation code. |
| 4. Independent model validation | Challenge model complexity against logistic regression, assess discrimination and calibration, and run a sensitivity scenario. The portfolio exercise illustrates methods an independent reviewer can reproduce. |
| 5. Model risk mitigants | Keep the benchmark for research and require current-population data, independent review and monitored deployment controls before any lending use. |

[Bank of England PRA Supervisory Statement SS1/23, April 2026 version](https://www.bankofengland.co.uk/prudential-regulation/publication/2023/may/model-risk-management-principles-for-banks-ss)

## Interview walkthrough

“I trained a TensorFlow challenger and compared it with logistic regression on the same 300-loan holdout. The challenger’s AUC was 0.791 versus 0.793 for logistic regression, the paired interval straddled zero, and its Brier score was worse, so I retained the benchmark. Before recommending live use, I’d want an independent reviewer and recent out-of-time data with a defined outcome horizon.”

After reproducing the project and being ready to discuss the design, a CV bullet could read:

> Built a TensorFlow/Keras credit-risk challenger and benchmarked it against logistic regression on 300 held-out loans using paired bootstrap AUC intervals, calibration, permutation importance and input sensitivity. Documented the decision to retain logistic regression in a PRA SS1/23-mapped validation report.
