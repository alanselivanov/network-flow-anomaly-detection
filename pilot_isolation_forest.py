"""Run an Isolation Forest pilot on the prepared CSE-CIC-IDS2018 partitions."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import duckdb
import joblib
import numpy as np
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parent
DATASET = "2018_corrected"
SEED = 42
ALPHA = 0.01
SAMPLES = {"train": 50000, "calibration": 50000, "dev": 100000}
MODEL_PARAMS = {"n_estimators": 200, "max_samples": 256, "random_state": SEED, "n_jobs": 1}
FILTERS = {"train": "is_benign", "calibration": "is_benign",
           "dev": "(is_benign OR is_attack)", "test": "(is_benign OR is_attack)"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sample(db, manifest, features, split, *, include_context=False, extra_fields=(), count=None):
    count = SAMPLES[split] if count is None else count
    days = [row for row in manifest["days"] if row["split"] == split]
    if not days:
        raise ValueError(f"No prepared days for {split}")
    parquet = [ROOT / row["parquet"] for row in days]
    for file, day in zip(parquet, days):
        if file.stat().st_size != day["parquet_bytes"]:
            raise ValueError(f"Prepared file differs from its manifest: {file}")
    feature_sql = ", ".join(f'"{name}"' for name in features)
    context_sql = ", protocol, dst_port_group" if include_context else ""
    extra_sql = "".join(f', "{name}"' for name in extra_fields)
    rows = db.execute(f"""
        SELECT source_file, source_row, label_raw, is_attack, {feature_sql}{context_sql}, flow_start_utc{extra_sql}
        FROM read_parquet(?)
        WHERE split = ? AND {FILTERS[split]}
        ORDER BY md5_number(concat(source_file, ':', source_row, ':', ?)), source_file, source_row
        LIMIT ?
    """, [[path.as_posix() for path in parquet], split, SEED, count]).fetchall()
    if len(rows) != count:
        raise ValueError(f"Expected {count} eligible rows for {split}, got {len(rows)}")
    keys = [(row[0], row[1]) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f"Repeated source keys in {split}")
    matrix = np.asarray([row[4:4 + len(features)] for row in rows], dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError(f"Non-finite features in {split}")
    metadata = {
        "rows": len(rows),
        "attack_rows": sum(row[3] for row in rows),
        "capture_days": [row["capture_date"] for row in days],
        "sample_keys_sha256": hashlib.sha256(json.dumps(keys).encode("utf-8")).hexdigest(),
        "source_crc32": {row["source_file"]: row["source_crc32"] for row in days},
    }
    return rows, matrix, metadata


def evaluate(actual, score, prediction, labels):
    tn = int((~actual & ~prediction).sum())
    fp = int((~actual & prediction).sum())
    fn = int((actual & ~prediction).sum())
    tp = int((actual & prediction).sum())
    if not (tn + fp and tp + fn):
        raise ValueError("Dev needs both benign and attack rows")
    attacks = Counter(label for label, is_attack in zip(labels, actual) if is_attack)
    detected = Counter(label for label, found in zip(labels, actual & prediction) if found)
    return {
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "fpr": fp / (fp + tn),
        "recall": tp / (tp + fn),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "roc_auc": float(roc_auc_score(actual, score)),
        "average_precision": float(average_precision_score(actual, score)),
        "attack_prevalence": (tp + fn) / len(actual),
        "by_attack_type": {
            name: {"rows": count, "detected": detected[name], "recall": detected[name] / count}
            for name, count in sorted(attacks.items())
        },
    }


def load_samples(splits=tuple(SAMPLES), *, include_context=False, extra_fields=(), sample_counts=None,
                 dataset=DATASET):
    filename = ROOT / "data" / "prepared" / dataset / "dataset_report.json"
    manifest = read_json(filename)
    features = read_json(ROOT / "audit" / "flow_schema.json")["baseline_model_inputs"]
    if not manifest["complete"] or manifest["dataset"] != dataset or manifest["model_input_columns"] != features:
        raise ValueError("The pilot requires a complete, compatible preparation report")
    samples = {}
    with duckdb.connect(config={"threads": 4, "memory_limit": "2GB"}) as db:
        for split in splits:
            samples[split] = sample(db, manifest, features, split, include_context=include_context,
                                    extra_fields=extra_fields, count=(sample_counts or {}).get(split))
            print(f"{split}: {samples[split][2]['rows']:,} rows", flush=True)
    if any(entry[2]["attack_rows"] for split, entry in samples.items() if split in ("train", "calibration")):
        raise ValueError("Train and calibration must contain only benign rows")
    days = [day for _, _, metadata in samples.values() for day in metadata["capture_days"]]
    if len(set(days)) != len(days):
        raise ValueError("Pilot partitions overlap by capture day")
    return features, samples


def calibrate_global(calibration_scores, score_name, alpha=ALPHA):
    if not len(calibration_scores) or not np.isfinite(calibration_scores).all():
        raise ValueError("Calibration requires finite scores")
    # A strict comparison to this order statistic gives at most alpha alerts on calibration.
    budget = math.floor(len(calibration_scores) * alpha)
    rank = len(calibration_scores) - budget - 1
    threshold = float(np.partition(calibration_scores, rank)[rank])
    calibration_alerts = int(np.count_nonzero(calibration_scores > threshold))
    if calibration_alerts > budget:
        raise ValueError("Global threshold exceeded the calibration budget")
    return {
        "value": threshold,
        "score": score_name,
        "comparison": "score > threshold",
        "calibration_target_fpr": alpha,
        "calibration_alerts": calibration_alerts,
        "calibration_fpr": calibration_alerts / len(calibration_scores),
        "calibration_ties_at_threshold": int(np.count_nonzero(calibration_scores == threshold)),
    }


def run(output):
    features, samples = load_samples()
    model = IsolationForest(**MODEL_PARAMS)
    model.fit(samples["train"][1])
    calibration_scores = -model.score_samples(samples["calibration"][1])
    calibration = calibrate_global(calibration_scores, "-IsolationForest.score_samples")
    threshold = calibration["value"]

    rows, dev_features, _ = samples["dev"]
    score = -model.score_samples(dev_features)
    prediction = score > threshold
    actual = np.asarray([row[3] for row in rows], dtype=bool)
    metrics = {
        "dataset": DATASET,
        "evaluation_split": "dev",
        "sampling": "Lowest MD5 ranks by source_file, source_row and seed, after the eligibility filters",
        "model_parameters": MODEL_PARAMS,
        "features": features,
        "versions": {"numpy": np.__version__, "sklearn": sklearn.__version__, "duckdb": duckdb.__version__},
        "samples": {split: entry[2] for split, entry in samples.items()},
        "threshold": calibration,
        "dev": evaluate(actual, score, prediction, [row[2] for row in rows]),
    }

    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "model.joblib"
    joblib.dump({"model": model, "features": features, "threshold": threshold}, model_path, compress=3)
    reloaded = joblib.load(model_path)
    if reloaded["threshold"] != threshold or not np.array_equal(
        -reloaded["model"].score_samples(dev_features), score
    ):
        raise ValueError("Saved model does not reproduce its scores")
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source_file", "source_row", "label_raw", "is_attack", "anomaly_score", "alert"))
        for row, value, alert in zip(rows, score, prediction):
            writer.writerow((*row[:3], int(row[3]), repr(float(value)), int(alert)))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics["dev"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "pilot" / "results")
    run(parser.parse_args().output)
