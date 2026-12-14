"""Train a dense autoencoder on benign CSE-CIC-IDS2018 flows and calibrate a global threshold."""

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path

import duckdb
import joblib
import numpy as np
import sklearn
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from pilot_isolation_forest import DATASET, ROOT, SEED, calibrate_global, evaluate, load_samples, read_json


MODEL_PARAMS = {
    "hidden_layer_sizes": (16, 8, 3, 8, 16),
    "activation": "relu",
    "loss": "squared_error",
    "solver": "adam",
    "batch_size": 512,
    "learning_rate_init": 0.001,
    "shuffle": False,
    "random_state": SEED,
}
HOLDOUT_FRACTION = 0.10
MAX_EPOCHS = 60
PATIENCE = 8


def prepare_inputs(matrix, scaler):
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("Autoencoder expects finite, nonnegative flow features")
    return scaler.transform(np.log1p(matrix))


def reconstruction_errors(model, inputs):
    errors = np.square(inputs - model.predict(inputs), dtype=np.float64)
    if not np.isfinite(errors).all():
        raise ValueError("Non-finite autoencoder reconstruction errors")
    return errors


def fit_autoencoder(rows, train, seed=SEED):
    """Reserve the latest portion of train as a separate early-stopping set."""
    times = np.asarray([row[-1] for row in rows], dtype="datetime64[us]")
    if np.isnat(times).any():
        raise ValueError("Missing training flow start time")
    cutoff = np.sort(times)[int(len(times) * (1 - HOLDOUT_FRACTION))]
    fit = train[times < cutoff]
    holdout = train[times >= cutoff]
    if not len(fit) or not len(holdout):
        raise ValueError("The temporal holdout must leave rows on both sides")
    if (fit < 0).any():
        raise ValueError("Cannot fit log1p on negative flow features")
    scaler = StandardScaler().fit(np.log1p(fit))
    fit, holdout = prepare_inputs(fit, scaler), prepare_inputs(holdout, scaler)

    model = MLPRegressor(**{**MODEL_PARAMS, "random_state": seed})
    rng = np.random.default_rng(seed)
    history = []
    best_mse = float("inf")
    best_model = None
    best_epoch = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        examples = fit[rng.permutation(len(fit))]
        model.partial_fit(examples, examples)
        mse = float(reconstruction_errors(model, holdout).mean())
        history.append({"epoch": epoch, "holdout_mse": mse})
        if mse < best_mse:
            best_model = deepcopy(model)
            best_epoch, best_mse = epoch, mse
        if epoch - best_epoch >= PATIENCE:
            break
    training = {
        "fit_rows": len(fit),
        "holdout_rows": len(holdout),
        "holdout_rule": "flow_start_utc >= cutoff from the last 10% of the ordered train pool",
        "holdout_start_utc": str(cutoff),
        "preprocessing": ["log1p", "StandardScaler fitted on fit rows"],
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_holdout_mse": best_mse,
        "history": history,
    }
    return best_model, scaler, training


def run(output):
    reference = read_json(ROOT / "pilot" / "results" / "metrics.json")
    features, samples = load_samples()
    sample_info = {split: entry[2] for split, entry in samples.items()}
    if reference["dataset"] != DATASET or reference["features"] != features or reference["samples"] != sample_info:
        raise ValueError("The prepared samples do not match the saved Isolation Forest run")

    train_rows, train_features, _ = samples["train"]
    model, scaler, training = fit_autoencoder(train_rows, train_features)
    print(f"Autoencoder: best epoch {training['best_epoch']}/{training['epochs_run']}", flush=True)
    calibration_features = prepare_inputs(samples["calibration"][1], scaler)
    calibration_scores = reconstruction_errors(model, calibration_features).mean(axis=1)
    calibration = calibrate_global(calibration_scores, "Mean squared error on scaled features")
    threshold = calibration["value"]
    if calibration["calibration_target_fpr"] != reference["threshold"]["calibration_target_fpr"]:
        raise ValueError("Calibration budget differs from Isolation Forest")

    rows, dev_matrix, _ = samples["dev"]
    dev_inputs = prepare_inputs(dev_matrix, scaler)
    errors = reconstruction_errors(model, dev_inputs)
    scores = errors.mean(axis=1)
    alerts = scores > threshold
    actual = np.asarray([row[3] for row in rows], dtype=bool)
    metrics = {
        "dataset": DATASET,
        "evaluation_split": "dev",
        "sampling": reference["sampling"],
        "model": "Dense autoencoder via MLPRegressor with identical input and target",
        "model_parameters": MODEL_PARAMS,
        "features": features,
        "versions": {"numpy": np.__version__, "sklearn": sklearn.__version__, "duckdb": duckdb.__version__},
        "samples": sample_info,
        "training": training,
        "threshold": calibration,
        "dev": evaluate(actual, scores, alerts, [row[2] for row in rows]),
        "isolation_forest_dev": reference["dev"],
    }

    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "model.joblib"
    joblib.dump({"model": model, "scaler": scaler, "input_transform": "log1p",
                 "features": features, "threshold": threshold}, model_path, compress=3)
    restored = joblib.load(model_path)
    restored_errors = reconstruction_errors(restored["model"], prepare_inputs(dev_matrix, restored["scaler"]))
    if restored["threshold"] != threshold or not np.array_equal(restored_errors, errors):
        raise ValueError("The saved autoencoder does not reproduce reconstruction errors")
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source_file", "source_row", "label_raw", "is_attack", "anomaly_score", "alert",
                         *(f"mse_{feature}" for feature in features)))
        for row, score, alert, per_feature in zip(rows, scores, alerts, errors):
            writer.writerow((*row[:3], int(row[3]), float(score), int(alert), *per_feature.tolist()))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics["dev"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "pilot" / "autoencoder_results")
    with threadpool_limits(limits=1):
        run(parser.parse_args().output)
