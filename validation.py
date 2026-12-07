"""Validation consumes frozen scoring functions and the untouched holdout."""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def paired_auc_interval(labels, benchmark, challenger, rng, replicates=2000):
    """Resample the same cases within each class for both models."""
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    differences = np.empty(replicates)
    for i in range(replicates):
        rows = np.concatenate([
            rng.choice(positive, len(positive), replace=True),
            rng.choice(negative, len(negative), replace=True),
        ])
        differences[i] = roc_auc_score(labels[rows], challenger[rows]) - roc_auc_score(labels[rows], benchmark[rows])
    lower, upper = np.quantile(differences, [0.025, 0.975])
    return {"estimate": float(roc_auc_score(labels, challenger) - roc_auc_score(labels, benchmark)),
            "ci95": [float(lower), float(upper)], "replicates": replicates}


def metrics(labels, scores):
    bins = np.minimum((5 * scores).astype(int), 4)
    calibration = []
    for index in np.unique(bins):
        mask = bins == index
        calibration.append({"count": int(mask.sum()), "mean_score": float(scores[mask].mean()),
                            "observed_bad_rate": float(labels[mask].mean())})
    return {"roc_auc": float(roc_auc_score(labels, scores)),
            "average_precision": float(average_precision_score(labels, scores)),
            "brier": float(brier_score_loss(labels, scores)),
            "calibration": calibration}


def evaluate(holdout, labels, logistic_score, neural_score, seed):
    rng = np.random.default_rng(seed)
    scorers = {"logistic": logistic_score, "tensorflow": neural_score}
    predictions = {name: score(holdout) for name, score in scorers.items()}
    base = {name: metrics(labels, scores) for name, scores in predictions.items()}
    paired = paired_auc_interval(labels, predictions["logistic"], predictions["tensorflow"], rng)

    scenario = holdout.assign(amount=holdout["amount"] * 1.20)
    stress = {}
    for name, score in scorers.items():
        shift = score(scenario) - predictions[name]
        stress[name] = {"mean_score_shift": float(shift.mean()),
                        "p95_absolute_shift": float(np.quantile(np.abs(shift), 0.95))}

    importance = {}
    for feature in holdout.columns:
        drops = []
        for _ in range(10):
            permuted = holdout.assign(**{feature: rng.permutation(holdout[feature])})
            drops.append(base["tensorflow"]["roc_auc"] - roc_auc_score(labels, neural_score(permuted)))
        importance[feature] = float(np.mean(drops))

    advances = paired["ci95"][0] > 0 and base["tensorflow"]["brier"] <= base["logistic"]["brier"]
    verdict = ("Advance the TensorFlow challenger to further research validation."
               if advances else "Retain logistic regression as the research benchmark.")
    return {"holdout": base, "paired_auc_difference": paired,
            "amount_plus_20_percent": stress,
            "tensorflow_permutation_auc_drop": dict(sorted(importance.items(), key=lambda item: -item[1])),
            "recommendation": verdict}
