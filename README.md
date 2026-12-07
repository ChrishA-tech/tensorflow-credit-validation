# TensorFlow Credit Risk Challenger Validation

Does a small neural network improve on logistic regression for ranking bad-credit outcomes? Both models use the same training data and preprocessing. The validation module scores the two frozen models on the same 300 held-out cases.

## Findings

| Holdout metric | Logistic regression | TensorFlow challenger |
|---|---:|---:|
| ROC AUC | 0.7929 | 0.7913 |
| Average precision | 0.6371 | 0.6193 |
| Brier score (lower is better) | 0.1608 | 0.1625 |

The paired AUC difference (TensorFlow minus logistic) was **−0.0016**, with a 95% stratified bootstrap interval of **[−0.0253, +0.0221]** over 2,000 resamples. The holdout leaves both an improvement and a deterioration plausible. Keep logistic regression as the research benchmark.

The [validation report](VALIDATION_REPORT.md) covers the study design, feature dependence, input sensitivity, limitations and PRA SS1/23 mapping. [Machine-readable results](results/metrics.json) include calibration bins and the dataset checksum. The [validation plan and findings log](VALIDATION_PLAN.md) adds noise robustness, scenario shifts, subgroup checks and partial dependence ([results](results/extended_metrics.json)); it logs an open finding that both models rank worse for applicants aged 30 or under.

## Reproduce on CPU

Use Python 3.11 or 3.12. The run was verified with Python 3.12 and TensorFlow 2.20.0.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

Read `run.py` to trace the split, preprocessing and Keras training. Read `validation.py` to trace the paired comparison. Run the project yourself and check whether the metric table and decision reproduce. To practice extending it, add a second prespecified input scenario, such as increasing duration by six months, and explain which variables would need to move together for that scenario to be plausible. If you tune the model after inspecting these results, confirm the revised model on fresh data.

## Dataset

The bundled CSV is the same representation used in [Credit Risk in R](https://github.com/ChrishA-tech/r-credit-risk/blob/master/data/german_credit.csv), derived from [UCI Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data), attributed to Hans Hofmann. This study uses the binary good/bad credit label. The source provides no verified default horizon for this exercise.
