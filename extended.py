"""Extra validation checks run after the main comparison: robustness, subgroups, explainability.

Nothing here touches the frozen models or changes results/metrics.json; it writes
results/extended_metrics.json. Subgroup columns are NOT model inputs: they are used only to
check whether performance differs across groups.
"""
import numpy as np
from sklearn.metrics import roc_auc_score

NOISE_LEVELS = (0.05, 0.10, 0.20)  # fraction of each numeric column's holdout std
NOISE_REPLICATES = 200


def noise_robustness(test, labels, scorers, seed):
    rng = np.random.default_rng(seed + 1)
    numeric = list(test.select_dtypes(include="number"))
    out = {}
    for level in NOISE_LEVELS:
        per_model = {name: [] for name in scorers}
        for _ in range(NOISE_REPLICATES):
            noisy = test.copy()
            for col in numeric:
                noisy[col] = test[col] + rng.normal(0, level * test[col].std(), len(test))
            for name, score in scorers.items():
                per_model[name].append(roc_auc_score(labels, score(noisy)))
        out[f"noise_{level:.2f}_sd"] = {
            name: {"mean_auc": float(np.mean(v)), "p2.5": float(np.quantile(v, .025)),
                   "p97.5": float(np.quantile(v, .975))} for name, v in per_model.items()}
    return out


def scenarios(test, scorers):
    base = {name: score(test) for name, score in scorers.items()}
    cases = {"duration_plus_6_months": test.assign(duration=test["duration"] + 6),
             "amount_minus_20_percent": test.assign(amount=test["amount"] * 0.80),
             "duration_plus_6_and_amount_plus_20": test.assign(duration=test["duration"] + 6,
                                                                 amount=test["amount"] * 1.20)}
    out = {}
    for label, frame in cases.items():
        out[label] = {}
        for name, score in scorers.items():
            shift = score(frame) - base[name]
            out[label][name] = {"mean_score_shift": float(shift.mean()),
                                "p95_absolute_shift": float(np.quantile(np.abs(shift), .95))}
    return out


def subgroups(groups, labels, scorers, test):
    """groups: DataFrame of excluded demographic columns aligned to the holdout."""
    preds = {name: score(test) for name, score in scorers.items()}
    out = {}
    age = np.where(groups["age"] <= 30, "age<=30", "age>30")
    views = {"age_band": age, "foreign_worker": groups["foreign_worker"].astype(str).to_numpy(),
             "personal_status_sex": groups["personal_status_sex"].astype(str).to_numpy()}
    for view, values in views.items():
        out[view] = {}
        for group in sorted(set(values)):
            mask = values == group
            y = labels[mask]
            row = {"n": int(mask.sum()), "observed_bad_rate": float(y.mean())}
            for name, p in preds.items():
                row[f"{name}_mean_score"] = float(p[mask].mean())
                ok = y.sum() >= 10 and (len(y) - y.sum()) >= 10
                row[f"{name}_auc"] = float(roc_auc_score(y, p[mask])) if ok else None
            row["note"] = "AUC withheld: fewer than 10 cases in a class" if row["logistic_auc"] is None else ""
            out[view][group] = row
    return out


def partial_dependence(test, scorers, features=("duration", "amount"), points=8):
    out = {}
    for feature in features:
        grid = np.unique(np.quantile(test[feature], np.linspace(0.05, 0.95, points)))
        out[feature] = {"grid": [float(g) for g in grid]}
        for name, score in scorers.items():
            out[feature][name] = [float(score(test.assign(**{feature: g})).mean()) for g in grid]
    return out


def logistic_top_coefficients(model, names, k=10):
    order = np.argsort(-np.abs(model.coef_[0]))[:k]
    return [{"feature": str(names[i]), "coefficient": float(model.coef_[0][i])} for i in order]


def run(test, labels, groups, scorers, seed, logistic_model, feature_names):
    return {
        "note": "Subgroup columns are not model inputs. Small groups give wide uncertainty; "
                "this is a monitoring check, not a fairness certification.",
        "noise_robustness_auc": noise_robustness(test, labels, scorers, seed),
        "input_scenarios": scenarios(test, scorers),
        "subgroups": subgroups(groups, labels, scorers, test),
        "partial_dependence_mean_score": partial_dependence(test, scorers),
        "logistic_top_coefficients": logistic_top_coefficients(logistic_model, feature_names),
    }
