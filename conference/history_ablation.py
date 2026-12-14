"""Evaluate flow only, recent history only, and their combination for both detectors."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from evaluate_history import (
    DATASETS, MODELS, ROOT, SEEDS, empirical_history_scores, score_results, write_comparison,
)
from improve_models import fit_model, score
from pilot_explanations import HISTORY_FIELDS
from pilot_isolation_forest import load_samples, read_json
from run_experiment import bootstrap_summary, temporal_blocks, write_json


OUTPUT = ROOT / "conference" / "results" / "history_ablation"
VARIANTS = ("flow_log", "history_only", "history_log")
CONTRASTS = (("history_only", "flow_log"), ("history_log", "flow_log"), ("history_log", "history_only"))
WIDTHS = (24, 12, 2, 12, 24)


def fit(job):
    dataset, model, variant, seed, features, x, times, path = job
    bundle, report = fit_model(model, seed, x, times, autoencoder_widths=WIDTHS)
    if report:
        training = {"fit_rows": report["fit_rows"], "validation_rows": report["holdout_rows"],
                    "holdout_cutoff": report["cutoff"], "best_epoch": report["best_epoch"],
                    "epochs_run": report["epochs_run"], "best_validation_mse": report["best_mse"]}
    else:
        training = {"fit_rows": len(x)}
    bundle.update(features=features, training=training)
    temporary = path.with_suffix(".joblib.tmp")
    joblib.dump(bundle, temporary, compress=3)
    temporary.replace(path)
    return dataset, model, variant, seed, training


def arrays(samples):
    values = {"flow_log": {}, "history_only": {}, "history_log": {}}
    for split, (rows, base, _) in samples.items():
        history = np.asarray([row[-3:] for row in rows], dtype=np.float32)
        values["flow_log"][split] = base
        values["history_only"][split] = history
        values["history_log"][split] = np.column_stack((base, history))
    return values


def feature_order(base):
    return {"flow_log": base, "history_only": list(HISTORY_FIELDS), "history_log": [*base, *HISTORY_FIELDS]}


def model_path(dataset, model, variant, seed, output, fresh):
    if not fresh and model == "isolation_forest":
        if variant != "history_only":
            return ROOT / "improvements" / dataset / f"{model}_{variant}_{seed}.joblib"
        if dataset == "2018_corrected":
            return ROOT / "improvements" / "isolation_refinement_2018_corrected" / f"history_only_{seed}.joblib"
    return output / "models" / dataset / f"{model}_{variant}_{seed}.joblib"


def train_missing(dataset, output, workers, fresh):
    selection = read_json(ROOT / "improvements" / dataset / "summary.json")
    base, train = load_samples(("train",), dataset=dataset, include_context=True, extra_fields=HISTORY_FIELDS,
                               sample_counts=selection["config"]["sample_counts"])
    assert train["train"][2] == selection["samples"]["train"]
    values = arrays(train)
    times = np.asarray([row[14] for row in train["train"][0]], dtype="datetime64[us]")
    order = feature_order(base)
    jobs = []
    for model in MODELS:
        for variant in VARIANTS:
            for seed in SEEDS:
                path = model_path(dataset, model, variant, seed, output, fresh)
                if path.exists():
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                jobs.append((dataset, model, variant, seed, order[variant], values[variant]["train"], times, path))
    print(dataset, "fits needed:", len(jobs), flush=True)
    if jobs:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = [pool.submit(fit, job) for job in jobs]
            for future in as_completed(pending):
                ds, model, variant, seed, report = future.result()
                print(ds, model, variant, seed, report.get("epochs_run", "fit"), flush=True)


def evaluate(dataset, output, fresh):
    prior = read_json(ROOT / "improvements" / dataset / "summary.json")
    features, samples = load_samples(("calibration", "test"), dataset=dataset, include_context=True,
                                    extra_fields=HISTORY_FIELDS, sample_counts=prior["config"]["sample_counts"])
    for split, sample in samples.items():
        assert sample[2] == prior["samples"][split]
    rows = samples["test"][0]
    actual = np.asarray([row[3] for row in rows], dtype=bool)
    times = [row[14] for row in rows]
    blocks, index, weights = temporal_blocks(times, 30, 2000, 1729)
    masks = (~actual, actual)
    counts = np.column_stack([np.bincount(index[mask], minlength=len(blocks)) for mask in masks])
    inputs = arrays(samples)
    order = feature_order(features)
    records, pairs, checkpoints = [], {}, []
    for model in MODELS:
        deltas = {pair: [] for pair in CONTRASTS}
        for seed in SEEDS:
            model_params, alerts = None, {}
            for variant in VARIANTS:
                path = model_path(dataset, model, variant, seed, output, fresh)
                bundle = joblib.load(path)
                assert bundle["features"] == order[variant]
                params = bundle["model"].get_params()
                assert params["random_state"] == seed
                if model == "autoencoder":
                    assert params["hidden_layer_sizes"] == WIDTHS
                    assert WIDTHS[2] < len(order[variant])
                else:
                    assert (params["n_estimators"], params["max_samples"]) == (300, 1024)
                if model_params is None:
                    model_params = params
                assert params == model_params
                matrix = inputs[variant]
                cal, test = (score(bundle, matrix[split], model) for split in ("calibration", "test"))
                points, alerts[variant] = score_results(dataset, model, variant, seed, cal, test, actual, rows)
                records.extend(points)
                if model == "isolation_forest" and variant == "history_only" and dataset == "2018_corrected":
                    earlier = read_json(ROOT / "improvements" / "isolation_refinement_2018_corrected" / f"test_{seed}.json")
                    assert points[1]["confusion"] == earlier["global"]["confusion"]
                relative_path = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
                checkpoints.append({"model": model, "variant": variant, "seed": seed,
                                    "path": relative_path.as_posix(), "params": params,
                                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                    "training": bundle.get("training", {})})
            for first, second in CONTRASTS:
                delta = alerts[first].astype(np.int8) - alerts[second].astype(np.int8)
                deltas[first, second].append({"block_deltas": np.column_stack([
                    np.bincount(index[mask], weights=delta[mask], minlength=len(blocks)) for mask in masks])})
            print(dataset, model, seed, "three inputs scored", flush=True)
        pairs[model] = {}
        for (first, second), evidence in deltas.items():
            receipt = bootstrap_summary(evidence, weights, counts, 2.0)
            receipt.pop("hypothesis_supported")
            pairs[model][f"{first}_minus_{second}"] = receipt
    history = inputs["history_only"]
    reference, cutoff = history["calibration"][::2], history["calibration"][1::2]
    _, cal = empirical_history_scores(reference, cutoff)
    _, test = empirical_history_scores(reference, history["test"])
    baseline, _ = score_results(dataset, "history_rank", "history_only", None, cal, test, actual, rows)
    records.extend(baseline)
    result = {"samples": prior["samples"], "inputs": order, "autoencoder_widths": WIDTHS,
              "results": records, "paired_at_1pct": pairs, "checkpoint_sha256": checkpoints}
    write_json(output / f"{dataset}.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--fresh", action="store_true", help="Train all model variants in a new output folder")
    parser.add_argument("--aggregate", action="store_true", help="Aggregate both completed dataset reports")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    selection = (args.dataset,) if args.dataset else DATASETS
    with threadpool_limits(limits=1):
        if args.aggregate:
            write_comparison(output, [read_json(output / f"{ds}.json") for ds in DATASETS])
        else:
            runs = []
            for dataset in selection:
                train_missing(dataset, output, args.workers, args.fresh)
                runs.append(evaluate(dataset, output, args.fresh))
            if not args.dataset:
                write_comparison(output, runs)


if __name__ == "__main__":
    main()
