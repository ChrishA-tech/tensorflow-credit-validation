"""Train a logistic benchmark and TensorFlow challenger, then validate once."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from validation import evaluate
import extended

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/german_credit.csv"
SEED = 42


def main():
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    data = pd.read_csv(DATA)
    if len(data) != 1000 or set(data["credit_risk"]) != {0, 1} or data.isna().any().any():
        raise ValueError("Expected the complete German Credit benchmark with binary labels.")
    target = (data.pop("credit_risk") == 0).astype(int)
    # Exclude the explicit demographic fields from both models.
    features = data.drop(columns=["age", "personal_status_sex", "foreign_worker"])
    develop, test, y_develop, y_test = train_test_split(
        features, target, test_size=0.30, stratify=target, random_state=SEED
    )
    train, tune, y_train, y_tune = train_test_split(
        develop, y_develop, test_size=0.20, stratify=y_develop, random_state=SEED
    )
    numeric = list(train.select_dtypes(include="number"))
    categorical = list(train.columns.difference(numeric))
    transform = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])
    x_train = transform.fit_transform(train).astype("float32")
    x_tune = transform.transform(tune).astype("float32")
    benchmark = LogisticRegression(max_iter=1000).fit(x_train, y_train)
    challenger = tf.keras.Sequential([
        tf.keras.Input(shape=(x_train.shape[1],)),
        tf.keras.layers.Dense(16, activation="relu", kernel_regularizer=tf.keras.regularizers.L2(0.001)),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    challenger.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.003), loss="binary_crossentropy")
    # Fixed mini-batches keep this runnable on a CPU without a tf.data thread pool.
    rng = np.random.default_rng(SEED)
    y_train_array = y_train.to_numpy(dtype="float32")
    y_tune_array = y_tune.to_numpy(dtype="float32")
    best_loss = np.inf
    best_weights = None
    best_epoch = 0
    for epoch in range(1, 81):
        for batch in np.array_split(rng.permutation(len(train)), 18):
            challenger.train_on_batch(x_train[batch], y_train_array[batch])
        scores = challenger(x_tune, training=False).numpy().ravel()
        loss = float(tf.keras.losses.binary_crossentropy(y_tune_array, scores))
        if loss < best_loss - 1e-4:
            best_loss, best_epoch = loss, epoch
            best_weights = challenger.get_weights()
        if epoch - best_epoch >= 8:
            break
    challenger.set_weights(best_weights)

    def logistic_score(frame):
        return benchmark.predict_proba(transform.transform(frame))[:, 1]

    def neural_score(frame):
        matrix = transform.transform(frame).astype("float32")
        return challenger(matrix, training=False).numpy().ravel()

    results = evaluate(test, y_test.to_numpy(), logistic_score, neural_score, SEED)
    results["run"] = {
        "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "tensorflow": tf.__version__, "seed": SEED,
        "split": {"train": len(train), "tune": len(tune), "holdout": len(test)},
        "best_epoch": best_epoch,
        "tuning_auc": {
            "logistic": roc_auc_score(y_tune, logistic_score(tune)),
            "tensorflow": roc_auc_score(y_tune, neural_score(tune)),
        },
    }
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    groups = data.loc[test.index, ["age", "personal_status_sex", "foreign_worker"]]
    extra = extended.run(test, y_test.to_numpy(), groups,
                         {"logistic": logistic_score, "tensorflow": neural_score}, SEED,
                         benchmark, transform.get_feature_names_out())
    (output / "extended_metrics.json").write_text(json.dumps(extra, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        "holdout": results["holdout"],
        "auc_comparison": results["paired_auc_difference"],
        "recommendation": results["recommendation"],
    }, indent=2))


if __name__ == "__main__":
    main()
