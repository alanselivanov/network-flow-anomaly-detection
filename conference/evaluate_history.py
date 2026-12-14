"""Replay a matched feature comparison on the prepared CICIDS releases."""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from improve_models import SEEDS, fit_model, matrices, metrics, score
from pilot_explanations import HISTORY_FIELDS
from pilot_isolation_forest import calibrate_global, load_samples, read_json
from run_experiment import bootstrap_summary, temporal_blocks, write_json


BUDGETS = (0.005, 0.01, 0.02)
MODELS = ("isolation_forest", "autoencoder")
VARIANTS = ("flow_log", "history_log")
DATASETS = ("2018_corrected", "2017_corrected")
MEASURES = ("fpr", "recall", "precision", "f1", "average_precision", "roc_auc")


def empirical_history_scores(calibration, test):
    """Maximum of three empirical upper ranks using a benign reference."""
    ordered = np.sort(calibration, axis=0)

    def percentile_rank(data):
        ranks = [np.searchsorted(ordered[:, j], data[:, j], side="right") / len(ordered)
                 for j in range(ordered.shape[1])]
        return np.max(ranks, axis=0)

    # Calibration can contain maxima tied with extreme future counts. Extend
    # the ordering beyond the observed support with the raw max-count ratio.
    def extended_rank(data):
        rank = percentile_rank(data)
        overflow = np.max(np.maximum(0, data / np.maximum(ordered[-1], 1) - 1), axis=1)
        return rank + overflow

    return extended_rank(calibration), extended_rank(test)


def score_results(dataset, model, variant, seed, cal, scores, actual, rows):
    if not np.isfinite(cal).all() or not np.isfinite(scores).all():
        raise ValueError("Calibration and test scores must be finite")
    results = []
    main_pred = None
    for alpha in BUDGETS:
        threshold = calibrate_global(cal, model, alpha)
        pred = scores > threshold["value"]
        if alpha == 0.01:
            main_pred = pred
        result = metrics(actual, scores, pred, rows)
        assert threshold["calibration_alerts"] <= int(len(cal) * alpha)
        assert sum(result["confusion"].values()) == len(rows)
        results.append({"dataset": dataset, "model": model, "variant": variant,
                        "seed": seed, "target": alpha, "calibration": threshold, **result})
    return results, main_pred


def evaluate_dataset(dataset, retrain):
    original = ROOT / "improvements" / dataset
    prereplay = read_json(original / "summary.json")
    splits = ("train", "calibration", "test") if retrain else ("calibration", "test")
    features, samples = load_samples(splits, dataset=dataset, include_context=True,
                                    extra_fields=HISTORY_FIELDS,
                                    sample_counts=prereplay["config"]["sample_counts"])
    for split, entry in samples.items():
        assert entry[2] == prereplay["samples"][split]
    rows, _, _ = samples["test"]
    actual = np.asarray([row[3] for row in rows], dtype=bool)
    inputs = {"flow_log": matrices(samples, 8), "history_log": matrices(samples, 11)}
    times = [row[14] for row in rows]
    blocks, block_id, weights = temporal_blocks(times, 30, 2000, 1729)
    counts = np.column_stack([np.bincount(block_id[mask], minlength=len(blocks))
                              for mask in (~actual, actual)])
    results, pairwise, checkpoints = [], {}, []
    cohort_days = np.asarray(times, dtype="datetime64[D]")
    daily = []
    for model in MODELS:
        deltas = []
        for seed in SEEDS:
            prediction = {}
            for variant in VARIANTS:
                matrix = inputs[variant]
                expected = features + list(HISTORY_FIELDS) if variant == "history_log" else features
                path = original / f"{model}_{variant}_{seed}.joblib"
                if retrain:
                    bundle, _ = fit_model(model, seed, matrix["train"], [row[14] for row in samples["train"][0]])
                    bundle["features"] = expected
                else:
                    bundle = joblib.load(path)
                    checkpoints.append({"path": path.relative_to(ROOT).as_posix(),
                                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
                assert bundle["features"] == expected
                cal, test = (score(bundle, matrix[split], model) for split in ("calibration", "test"))
                records, prediction[variant] = score_results(dataset, model, variant, seed, cal, test, actual, rows)
                results.extend(records)
                if variant == "history_log" and not retrain:
                    prior = read_json(original / f"{model}_test_{seed}.json")["global"]
                    assert records[1]["confusion"] == prior["confusion"]
            delta = prediction["history_log"].astype(np.int8) - prediction["flow_log"].astype(np.int8)
            deltas.append({"block_deltas": np.column_stack([
                np.bincount(block_id[mask], weights=delta[mask], minlength=len(blocks))
                for mask in (~actual, actual)])})
            for day in np.unique(cohort_days):
                for variant, pred in prediction.items():
                    mask = cohort_days == day
                    daily.append({"dataset": dataset, "model": model, "variant": variant, "seed": seed,
                                  "day": str(day), "attacks": int((mask & actual).sum()),
                                  "benign": int((mask & ~actual).sum()), "tp": int((mask & actual & pred).sum()),
                                  "fp": int((mask & ~actual & pred).sum())})
            print(dataset, model, seed, "both feature sets scored", flush=True)
        pairwise[model] = bootstrap_summary(deltas, weights, counts, 2.0)
        pairwise[model].pop("hypothesis_supported")
    # A train-free comparator using the same historical quantities and budget.
    # Split the benign calibration pool to separate rank estimation from cutoff.
    history = inputs["history_log"]
    reference, cutoff = history["calibration"][::2, 8:], history["calibration"][1::2, 8:]
    _, cal = empirical_history_scores(reference, cutoff)
    _, test = empirical_history_scores(reference, history["test"][:, 8:])
    simple, _ = score_results(dataset, "history_rank", "history_only", None, cal, test, actual, rows)
    results.extend(simple)
    return {"samples": prereplay["samples"], "results": results, "paired_history_minus_flow_1pct": pairwise,
            "daily_at_1pct": daily, "checkpoint_sha256": checkpoints}


def write_comparison(output, runs):
    groups = {}
    for run in runs:
        for item in run["results"]:
            key = tuple(item[column] for column in ("dataset", "model", "variant", "target"))
            groups.setdefault(key, []).append(item)
    fields = ["dataset", "model", "variant", "target", "runs", *MEASURES, "calibration_fpr"]
    with (output / "matched_feature_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for key, records in groups.items():
            writer.writerow([*key, len(records), *[float(np.mean([r[m] for r in records])) for m in MEASURES],
                             float(np.mean([r["calibration"]["calibration_fpr"] for r in records]))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrain", action="store_true", help="Train all matched configurations instead of using saved fits")
    parser.add_argument("--output", type=Path, default=ROOT / "conference" / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        runs = []
        for dataset in DATASETS:
            result = evaluate_dataset(dataset, args.retrain)
            write_json(args.output / f"{dataset}.json", result)
            runs.append(result)
        write_comparison(args.output, runs)


if __name__ == "__main__":
    main()
