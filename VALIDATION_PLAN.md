# Validation plan and findings log

Scope: one challenger model (Keras network) against one benchmark (logistic regression) on the German Credit data. This is a self-run exercise by the model's author, so it is **not** independent validation. It follows the structure a second-line reviewer would use.

## 1. Model inventory

| Item | Benchmark | Challenger |
|---|---|---|
| Model | Logistic regression, `max_iter=1000` | Keras Dense(16, ReLU, L2 0.001) to sigmoid |
| Inputs | 17 fields; `age`, `personal_status_sex`, `foreign_worker` excluded | Same |
| Data | 1,000 cases: 560 train, 140 tune, 300 holdout, stratified | Same split |
| Intended use | Research comparison only; not for credit decisions | Same |
| Owner and reviewer | Same person (author) | Same person (author) |

## 2. Tests and acceptance rules (fixed before the extended run)

| Test | Rule | Result |
|---|---|---|
| Discrimination | Paired bootstrap AUC difference, 2,000 resamples; promote only if lower bound > 0 and Brier not worse | AUC diff −0.0016 [−0.0253, +0.0221]; Brier 0.1625 vs 0.1608. **Not promoted** |
| Input noise | Gaussian noise at 5%, 10%, 20% of each numeric field's holdout std, 200 replicates | Mean AUC moved by at most 0.001 for both models (20% noise: logistic 0.792, TensorFlow 0.791). No material degradation |
| Input scenarios | Duration +6 months; amount −20%; both shifts | Scores rise with longer duration in both models (mean +0.024 logistic, +0.033 TensorFlow). Directionally sensible |
| Explainability | Partial dependence on duration and amount; logistic coefficients; permutation importance in the main report | See below |
| Subgroups | AUC and mean score by age band, foreign-worker flag and personal status, on columns excluded from the model | See findings |

## 3. Findings and remediation log

| ID | Finding | Severity | Status |
|---|---|---|---|
| F1 | Challenger is not distinguishable from the benchmark on 300 holdout cases | Informational | Closed: retain logistic regression |
| F2 | Both models rank worse for applicants aged 30 or under (AUC 0.73 logistic, 0.73 TensorFlow) than for those over 30 (0.84, 0.85). Observed bad rate 38% vs 24%; both models over-predict risk for the older group (mean score 0.28 vs 0.24 observed) and under-predict for the younger (0.35 vs 0.38) | Medium | **Open.** Age is excluded from inputs, so this is a performance gap, not a use of age. Needs more data and a decision on whether a separate calibration is justified |
| F3 | The network's partial dependence on loan amount is nearly flat (mean score 0.298 to 0.350 across the range) while logistic regression rises from 0.266 to 0.431. The two models disagree on how much amount matters | Low | Open. Consistent with the network adding no measurable value here |
| F4 | `foreign_worker = no` has 9 cases, and two personal-status groups have 12 and 25. AUC is withheld below 10 cases per class | Limitation | Cannot be tested on this sample |
| F5 | Duration +6 months moves TensorFlow's 95th-percentile score by 0.065 vs 0.038 for logistic regression: the network is more sensitive to this input | Low | Open. Monitor if the network were ever adopted |

## 4. Not done

- No independent reviewer. The author built and tested both models.
- No SHAP. Explainability is limited to coefficients, permutation importance and partial dependence.
- No out-of-time data. The source has no dates, and the default horizon is unknown.
- Subgroup results are a monitoring check with wide uncertainty, not a fairness certification.

Reproduce: `python run.py` writes `results/metrics.json` (unchanged) and `results/extended_metrics.json`.
