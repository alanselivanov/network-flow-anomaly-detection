"""Run the configured held-out CICIDS evaluation over the model seeds."""

import argparse
import csv
import json
from collections import Counter
from io import StringIO
from itertools import combinations
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from scipy.stats import binomtest
from sklearn.ensemble import IsolationForest
from threadpoolctl import threadpool_limits

from pilot_autoencoder import fit_autoencoder
from pilot_context_thresholds import (
    GLOBAL, MODELS, apply_thresholds, cap_calibration_budget, context_key, fit_thresholds,
    resolve_threshold, scope, score_model,
)
from pilot_explanations import (
    HISTORY_FIELDS, check_controls, controlled_inputs, explain, model_evidence, profile_groups,
)
from pilot_isolation_forest import DATASET, MODEL_PARAMS, ROOT, evaluate, load_samples, read_json


CONFIG = ROOT / "experiment" / "config.json"
METRICS = ("fpr", "recall", "precision", "f1", "roc_auc", "average_precision")


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def get_threshold_decisions(calibration, test, keys, alpha, min_count):
    thresholds, counts = fit_thresholds(calibration, keys["calibration"], min_count, alpha)
    cal_limits, cal_resolved = apply_thresholds(keys["calibration"], thresholds, counts)
    budget = int(np.count_nonzero(calibration > thresholds[GLOBAL]))
    adjusted, offset = cap_calibration_budget(calibration, cal_limits, cal_resolved, thresholds, budget)
    cal_adjusted = np.asarray([adjusted[key] for key, _ in cal_resolved])
    test_limits, test_resolved = apply_thresholds(keys["test"], adjusted, counts)
    return test > thresholds[GLOBAL], test > test_limits, test_limits, {
        "global_alerts": budget,
        "unadjusted_context_alerts": int(np.count_nonzero(calibration > cal_limits)),
        "context_alerts": int(np.count_nonzero(calibration > cal_adjusted)),
        "offset": offset,
        "scope_counts": dict(sorted(Counter(scope(key) for key, _ in test_resolved).items())),
        "threshold_table": [{"protocol": key[0], "dst_port_group": key[1],
                             "calibration_rows": count, "value": adjusted.get(key)}
                            for key, count in counts.items()],
    }


def train_model(name, seed, train_rows, train):
    if name == "isolation_forest":
        model = IsolationForest(**{**MODEL_PARAMS, "random_state": seed}).fit(train)
        return {"model": model}, {"fit_rows": len(train)}
    model, scaler, metadata = fit_autoencoder(train_rows, train, seed)
    return {"model": model, "scaler": scaler}, metadata


def discordant(global_alert, context_alert):
    removed = int((global_alert & ~context_alert).sum())
    added = int((~global_alert & context_alert).sum())
    p_value = float(binomtest(removed, removed + added).pvalue) if removed + added else 1.0
    return {"global_only": removed, "context_only": added, "exact_mcnemar_p": p_value}


def temporal_blocks(times, block_minutes, replicates, seed):
    time = np.asarray(times, dtype="datetime64[us]")
    if np.isnat(time).any():
        raise ValueError("Missing test timestamps")
    # Floor UTC time to nonoverlapping blocks. Resample the same number within each day.
    bucket = time.astype("datetime64[m]").astype(np.int64) // block_minutes
    unique, indices = np.unique(bucket, return_inverse=True)
    day = unique * block_minutes // (24 * 60)
    rng = np.random.default_rng(seed)
    weights = np.zeros((replicates, len(unique)), dtype=np.int16)
    for current in np.unique(day):
        members = np.flatnonzero(day == current)
        weights[:, members] = rng.multinomial(len(members), np.full(len(members), 1 / len(members)), size=replicates)
    return unique, indices, weights


def bootstrap_summary(model_rows, weights, block_class_counts, recall_limit):
    block_deltas = np.mean([row["block_deltas"] for row in model_rows], axis=0)
    numerators = weights @ block_deltas
    denominators = weights @ block_class_counts
    output = {}
    for index, name in enumerate(("fpr", "recall")):
        supported = denominators[:, index] > 0
        interval = 100 * np.quantile(numerators[supported, index] / denominators[supported, index], [0.025, 0.975])
        output[name] = {
            "delta_pp": 100 * float(block_deltas[:, index].sum() / block_class_counts[:, index].sum()),
            "ci95_pp": interval.tolist(),
            "valid_bootstrap_replicates": int(supported.sum()),
            "blocks_with_class": int(np.count_nonzero(block_class_counts[:, index])),
        }
    output["hypothesis_supported"] = (output["fpr"]["ci95_pp"][1] < 0
                                       and output["recall"]["ci95_pp"][0] >= -recall_limit)
    return output


def main_explanations(name, bundle, test, rows, histories, features, profiles, selected_profiles,
                      context_alert, cohort_size, expected_explanations):
    indices = np.flatnonzero(context_alert[:cohort_size])
    if len(indices):
        _, contributions = model_evidence(name, bundle, test[indices], np.arange(len(indices)))
    else:
        contributions = np.empty((0, len(features)))
    results = {}
    agreement = Counter({"eligible_attack_alerts": 0, "compatible_alerts": 0, "category_assigned": 0})
    for index, contribution in zip(indices, contributions, strict=True):
        item = explain(test[index], contribution, histories[index], features, profiles[selected_profiles[index]])
        category = next(iter(item["categories"]), "unassigned")
        top = [entry["feature"] for entry in item["top_features"]]
        key = f"{rows[index][0]}:{rows[index][1]}"
        results[key] = {"category": category, "top": top}
        agreement["category_assigned"] += bool(item["categories"])
        expected = expected_explanations.get(rows[index][2]) if rows[index][3] else None
        if expected:
            observed = set(item["categories"]) | {entry["category"] for entry in item["history_observations"]}
            agreement["eligible_attack_alerts"] += 1
            agreement["compatible_alerts"] += expected in observed
    return results, dict(agreement)


def stability(runs):
    shared = exact = unions = 0
    top_overlap = 0.0
    for first, second in combinations(runs, 2):
        a, b = first["explanations"], second["explanations"]
        common = a.keys() & b.keys()
        shared += len(common)
        unions += len(a.keys() | b.keys())
        for key in common:
            exact += a[key]["category"] == b[key]["category"]
            x, y = set(a[key]["top"]), set(b[key]["top"])
            top_overlap += len(x & y) / len(x | y) if x or y else 1
    return {"joint_alert_pairs": shared, "alert_union_pairs": unions,
            "alert_jaccard": shared / unions if unions else None,
            "same_category": exact / shared if shared else None,
            "top_feature_jaccard": top_overlap / shared if shared else None}


def run(output, config):
    dataset = config["dataset"]
    schema = read_json(ROOT / "audit" / "flow_schema.json")
    if dataset not in (schema["primary_release"], schema["supplementary_release"]):
        raise ValueError(f"Unsupported prepared dataset: {dataset}")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", config)
    features, samples = load_samples(("train", "calibration", "test"), include_context=True,
                                     extra_fields=HISTORY_FIELDS, sample_counts=config["sample_counts"], dataset=dataset)
    test_rows, test_matrix, _ = samples["test"]
    cal_rows, cal_matrix, _ = samples["calibration"]
    train_rows, train_matrix, _ = samples["train"]
    meta = 4 + len(features)
    # The training helper expects the flow timestamp as each row's final field.
    train_rows = [(*row[:meta], row[meta + 2]) for row in train_rows]
    allowed = set(schema["context"]["port_groups_for_pilot"]) | {"other"}
    keys = {split: [context_key(*row[meta:meta + 2], allowed) for row in samples[split][0]]
            for split in ("calibration", "test")}
    actual = np.asarray([row[3] for row in test_rows], dtype=bool)
    labels = [row[2] for row in test_rows]
    block_ids, assignments, weights = temporal_blocks([row[meta + 2] for row in test_rows],
                                                       config["block_minutes"], config["bootstrap_replicates"],
                                                       config["bootstrap_seed"])
    block_class_counts = np.column_stack([np.bincount(assignments[mask], minlength=len(block_ids))
                                          for mask in (~actual, actual)])
    counts = config["min_count"]
    cal_history = np.asarray([row[-3:] for row in cal_rows], dtype=float)
    histories = np.asarray([row[-3:] for row in test_rows], dtype=float)
    profiles, profile_counts = profile_groups(keys["calibration"], np.column_stack((cal_matrix, cal_history)), counts)
    profile_lookup = {key: resolve_threshold(key, profiles, profile_counts)[0] for key in set(keys["test"])}
    selected_profiles = [profile_lookup[key] for key in keys["test"]]
    control_indices, scenarios = controlled_inputs(features, test_rows, test_matrix, config["controlled_rows"])
    results = {}
    with ((output / "metrics_by_seed.csv").open("w", encoding="utf-8", newline="") as metrics_file,
          (output / "controlled_cases.csv").open("w", encoding="utf-8", newline="") as cases_file):
        metrics, cases = csv.writer(metrics_file), csv.writer(cases_file)
        metrics.writerow(("model", "seed", "threshold", *METRICS, "tn", "fp", "fn", "tp"))
        cases.writerow(("model", "seed", "scenario", "source_file", "source_row", "original_alert",
                        "score_scaled", "threshold_scaled", "alert", "categories", "expected_category_with_alert"))
        for name in MODELS:
            model_rows = []
            for seed in config["seeds"]:
                started = perf_counter()
                bundle, training = train_model(name, seed, train_rows, train_matrix)
                fit_seconds = perf_counter() - started
                started = perf_counter()
                raw_cal = score_model(name, bundle, cal_matrix)
                raw_test = score_model(name, bundle, test_matrix)
                score_seconds = perf_counter() - started
                p25, median, p75 = np.quantile(raw_cal, [0.25, 0.5, 0.75]).tolist()
                scale = p75 - p25 or 1.0
                scaling = {"median": median, "scale": scale}
                cal, test = (raw_cal - median) / scale, (raw_test - median) / scale
                global_alert, context_alert, limits, thresholds = get_threshold_decisions(
                    cal, test, keys, config["alpha"], counts
                )
                baseline = evaluate(actual, raw_test, global_alert, labels)
                adaptive = evaluate(actual, raw_test, context_alert, labels)
                delta = context_alert.astype(np.int8) - global_alert.astype(np.int8)
                blocks = np.column_stack([np.bincount(assignments[mask], weights=delta[mask], minlength=len(block_ids))
                                          for mask in (~actual, actual)])
                sensitivity = []
                for case in config["sensitivity"]:
                    g, c, _, receipt = get_threshold_decisions(cal, test, keys, **case)
                    sensitivity.append({
                        **case, "global_fpr": float(g[~actual].mean()), "context_fpr": float(c[~actual].mean()),
                        "global_recall": float(g[actual].mean()), "context_recall": float(c[actual].mean()),
                        "global_calibration_alerts": receipt["global_alerts"],
                        "context_calibration_alerts": receipt["context_alerts"],
                    })
                started = perf_counter()
                explanations, agreement = main_explanations(
                    name, bundle, test_matrix, test_rows, histories, features, profiles, selected_profiles,
                    context_alert, config["explanation_cohort_size"], config["expected_explanations"]
                )
                explanation_seconds = perf_counter() - started
                # Keep the control output schema fixed while adding the seed column.
                selected = {i: {"context_threshold_scaled": limits[i], "context_alert": str(int(context_alert[i])),
                                "source_file": test_rows[i][0], "source_row": test_rows[i][1]} for i in control_indices}
                buffer = StringIO(newline="")
                controlled = check_controls(name, bundle, control_indices, scenarios, selected, histories,
                                            selected_profiles, profiles, features, scaling, csv.writer(buffer))
                buffer.seek(0)
                for row in csv.reader(buffer):
                    cases.writerow((row[0], seed, *row[1:]))
                receipt = {
                    "seed": seed, "training": training, "score_scaling": scaling, "calibration": thresholds,
                    "global": baseline, "context": adaptive, "mcnemar_benign": discordant(global_alert[~actual], context_alert[~actual]),
                    "sensitivity": sensitivity, "explanation_agreement": agreement, "controlled": controlled,
                    "fit_seconds": fit_seconds, "score_seconds": score_seconds, "explanation_seconds": explanation_seconds,
                    "block_deltas": blocks.tolist(), "explanations": explanations,
                }
                model_rows.append(receipt)
                write_json(output / f"{name}_{seed}.json", receipt)
                joblib.dump({**bundle, "features": features}, output / f"{name}_{seed}.joblib", compress=3)
                for method, result in (("global", baseline), ("context", adaptive)):
                    metrics.writerow((name, seed, method, *(result[key] for key in METRICS),
                                      *(result["confusion"][key] for key in ("tn", "fp", "fn", "tp"))))
                metrics_file.flush()
                cases_file.flush()
                print(f"{name} seed {seed}: FPR {baseline['fpr']:.5f} -> {adaptive['fpr']:.5f}; "
                      f"Recall {baseline['recall']:.5f} -> {adaptive['recall']:.5f}", flush=True)
            agreement_total = Counter()
            for row in model_rows:
                agreement_total.update(row["explanation_agreement"])
            results[name] = {
                "means": {method: {key: float(np.mean([row[method][key] for row in model_rows])) for key in METRICS}
                          for method in ("global", "context")},
                "tests": bootstrap_summary(model_rows, weights, block_class_counts, config["max_recall_loss_pp"]),
                "explanation_stability": stability(model_rows),
                "explanation_agreement": dict(agreement_total),
            }
    manifest = read_json(ROOT / "data" / "prepared" / dataset / "dataset_report.json")
    all_test_attacks = Counter()
    for day in manifest["days"]:
        if day["split"] == "test":
            for label in day["labels"]:
                if label["status"] == "attack":
                    all_test_attacks[label["label"]] += label["rows"]
    write_json(output / "summary.json", {
        "scope": f"Held-out {dataset} sample",
        "dataset": dataset,
        "samples": {split: entry[2] for split, entry in samples.items()},
        "test_attacks_full_partition": dict(all_test_attacks),
        "test_attacks_sample": dict(Counter(label for label, attack in zip(labels, actual) if attack)),
        "bootstrap": {"utc_block_ids": block_ids.tolist(), "class_counts_benign_attack": block_class_counts.tolist()},
        "models": results,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = read_json(args.config)
    default_output = "results" if config["dataset"] == DATASET else "results_2017"
    with threadpool_limits(limits=1):
        run(args.output or ROOT / "experiment" / default_output, config)
