"""Compare global and context thresholds using the two saved pilot models."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from pilot_autoencoder import prepare_inputs, reconstruction_errors
from pilot_isolation_forest import ALPHA, DATASET, ROOT, calibrate_global, evaluate, load_samples, read_json


MODELS = {"isolation_forest": "results", "autoencoder": "autoencoder_results"}
GLOBAL = (None, None)
MIN_COUNT = 1000


def context_key(protocol, port_group, allowed_groups):
    if protocol is None or not 1 <= protocol <= 255:
        return GLOBAL
    return protocol, port_group if port_group in allowed_groups else None


def scope(key):
    protocol, group = key
    if group is not None:
        return "protocol_port"
    return "protocol" if protocol is not None else "global"


def fit_thresholds(scores, keys, min_count, alpha=ALPHA):
    """Use benign calibration scores for every eligible level of the hierarchy."""
    groups = {GLOBAL: scores}
    context_scores = defaultdict(list)
    for key, score in zip(keys, scores, strict=True):
        protocol, group = key
        if protocol is not None:
            context_scores[(protocol, None)].append(score)
        if group is not None:
            context_scores[key].append(score)
    groups.update({key: np.asarray(values) for key, values in context_scores.items()})
    counts = {key: len(values) for key, values in groups.items()}
    thresholds = {
        key: calibrate_global(values, "Scaled anomaly score", alpha)["value"]
        for key, values in groups.items() if key == GLOBAL or len(values) >= min_count
    }
    return thresholds, counts


def resolve_threshold(key, thresholds, counts):
    """Return the applied context and the reason for its selection."""
    if key == GLOBAL:
        return GLOBAL, "unknown_protocol"
    if key in thresholds:
        return key, "matching_context" if key[1] is not None else "port_group_unavailable"
    parent = (key[0], None)
    if key[1] is not None and parent in thresholds:
        return parent, "insufficient_port_context" if key in counts else "unseen_port_context"
    return GLOBAL, "insufficient_protocol" if parent in counts else "unseen_protocol"


def apply_thresholds(keys, thresholds, counts):
    lookup = {key: resolve_threshold(key, thresholds, counts) for key in set(keys)}
    resolved = [lookup[key] for key in keys]
    values = np.asarray([thresholds[applied] for applied, _ in resolved])
    return values, resolved


def cap_calibration_budget(scores, limits, resolved, thresholds, budget):
    """Correct aggregate overrun while preserving the exact global fallback."""
    raw_alerts = scores > limits
    if int(raw_alerts.sum()) <= budget:
        return thresholds, 0.0
    specific = np.asarray([key != GLOBAL for key, _ in resolved])
    free_alerts = budget - int(raw_alerts[~specific].sum())
    margins = scores[specific] - limits[specific]
    rank = len(margins) - free_alerts - 1
    offset = float(np.partition(margins, rank)[rank])
    adjusted = {
        key: value if key == GLOBAL else float(np.nextafter(value + offset, np.inf))
        for key, value in thresholds.items()
    }
    if sum(score > adjusted[key] for score, (key, _) in zip(scores, resolved, strict=True)) > budget:
        raise ValueError("Context thresholds exceeded the global calibration budget after correction")
    return adjusted, offset


def score_model(name, bundle, matrix):
    if name == "isolation_forest":
        return -bundle["model"].score_samples(matrix)
    inputs = prepare_inputs(matrix, bundle["scaler"])
    return reconstruction_errors(bundle["model"], inputs).mean(axis=1)


def context_breakdown(keys, actual, global_alert, context_alert):
    groups = defaultdict(Counter)
    for key, attack, base, adaptive in zip(keys, actual, global_alert, context_alert, strict=True):
        group = groups[key]
        group["attacks" if attack else "benign"] += 1
        event = "tp" if attack else "fp"
        group[f"global_{event}"] += int(base)
        group[f"context_{event}"] += int(adaptive)
    return [{"protocol": key[0], "dst_port_group": key[1], **group}
            for key, group in sorted(groups.items(), key=lambda item: (item[0][0] or 0, item[0][1] or ""))]


def threshold_rows(name, thresholds, unadjusted, counts, observed, median, scale):
    for key in sorted(counts.keys() | set(observed), key=lambda key: (key[0] or 0, key[1] or "")):
        applied, reason = (GLOBAL, "global_reference") if key == GLOBAL else resolve_threshold(key, thresholds, counts)
        yield (name, scope(key), *key, counts.get(key, 0), int(key in thresholds),
               scope(applied), *applied, reason, unadjusted[applied],
               thresholds[applied], median + scale * thresholds[applied])


def compare(name, path, features, samples, keys, min_count, predictions, threshold_table):
    reference = read_json(path / "metrics.json")
    sample_info = {split: entry[2] for split, entry in samples.items()}
    if (reference["dataset"] != DATASET or reference["features"] != features
            or any(reference["samples"][split] != info for split, info in sample_info.items())
            or reference["threshold"]["calibration_target_fpr"] != ALPHA):
        raise ValueError(f"Prepared samples or settings differ from the saved {name} run")
    bundle = joblib.load(path / "model.joblib")
    if bundle["features"] != features or bundle["threshold"] != reference["threshold"]["value"]:
        raise ValueError(f"Saved {name} model and report disagree")
    raw_calibration = score_model(name, bundle, samples["calibration"][1])
    rows, matrix, _ = samples["dev"]
    raw_dev = score_model(name, bundle, matrix)
    if not np.isfinite(raw_calibration).all() or not np.isfinite(raw_dev).all():
        raise ValueError(f"Non-finite anomaly scores for {name}")
    low, median, high = np.quantile(raw_calibration, [0.25, 0.5, 0.75])
    scale = float(high - low) or 1.0
    median = float(median)
    # Use a single increasing transformation per model, shared by all contexts.
    cal_scores = (raw_calibration - median) / scale
    dev_scores = (raw_dev - median) / scale
    unadjusted, counts = fit_thresholds(cal_scores, keys["calibration"], min_count)
    raw_cal_limits, cal_resolved = apply_thresholds(keys["calibration"], unadjusted, counts)
    raw_dev_limits, dev_resolved = apply_thresholds(keys["dev"], unadjusted, counts)
    global_cal = cal_scores > unadjusted[GLOBAL]
    global_dev = dev_scores > unadjusted[GLOBAL]
    if (not np.array_equal(global_cal, raw_calibration > bundle["threshold"])
            or not np.array_equal(global_dev, raw_dev > bundle["threshold"])):
        raise ValueError(f"Recomputed global threshold does not preserve {name} baseline decisions")
    budget = int(global_cal.sum())
    if budget != reference["threshold"]["calibration_alerts"]:
        raise ValueError(f"Recomputed calibration alert count differs for {name}")
    thresholds, offset = cap_calibration_budget(cal_scores, raw_cal_limits, cal_resolved, unadjusted, budget)
    cal_limits = np.asarray([thresholds[key] for key, _ in cal_resolved])
    dev_limits = np.asarray([thresholds[key] for key, _ in dev_resolved])
    adaptive_cal = cal_scores > cal_limits
    adaptive_dev = dev_scores > dev_limits
    raw_cal_alerts = cal_scores > raw_cal_limits
    raw_dev_alerts = dev_scores > raw_dev_limits
    actual = np.asarray([row[3] for row in rows], dtype=bool)
    labels = [row[2] for row in rows]
    baseline = evaluate(actual, raw_dev, global_dev, labels)
    if baseline != reference["dev"]:
        raise ValueError(f"Global {name} metrics differ from the saved pilot")
    adaptive = evaluate(actual, raw_dev, adaptive_dev, labels)
    uncorrected = evaluate(actual, raw_dev, raw_dev_alerts, labels)
    with (predictions / f"{name}_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source_file", "source_row", "label_raw", "is_attack", "protocol", "dst_port_group",
                         "raw_score", "scaled_score", "global_threshold_scaled", "unadjusted_threshold_scaled",
                         "context_threshold_scaled",
                         "threshold_scope", "threshold_protocol", "threshold_port_group", "resolution",
                         "global_alert", "context_unadjusted_alert", "context_alert"))
        for row, raw, score, raw_limit, limit, (applied, reason), base, raw_alert, adaptive_alert in zip(
            rows, raw_dev, dev_scores, raw_dev_limits, dev_limits, dev_resolved, global_dev, raw_dev_alerts,
            adaptive_dev, strict=True
        ):
            writer.writerow((*row[:3], int(row[3]), *row[-3:-1], float(raw), float(score),
                             thresholds[GLOBAL], float(raw_limit), float(limit), scope(applied), *applied, reason,
                             int(base), int(raw_alert), int(adaptive_alert)))
    threshold_table.writerows(threshold_rows(name, thresholds, unadjusted, counts, keys["dev"], median, scale))
    return {
        "score_scaling": {"median": median, "scale": scale, "method": "calibration median and IQR"},
        "calibration": {
            "rows": len(cal_scores),
            "global_alerts": int(global_cal.sum()),
            "context_unadjusted_alerts": int(raw_cal_alerts.sum()),
            "context_alerts": int(adaptive_cal.sum()),
            "global_fpr": float(global_cal.mean()),
            "context_unadjusted_fpr": float(raw_cal_alerts.mean()),
            "context_fpr": float(adaptive_cal.mean()),
            "context_offset_scaled": offset,
            "scope_usage": dict(sorted(Counter(scope(key) for key, _ in cal_resolved).items())),
        },
        "dev": {
            "global": baseline,
            "context_unadjusted": uncorrected,
            "context": adaptive,
            "delta_fpr_pp": 100 * (adaptive["fpr"] - baseline["fpr"]),
            "delta_recall_pp": 100 * (adaptive["recall"] - baseline["recall"]),
            "scope_usage": dict(sorted(Counter(scope(key) for key, _ in dev_resolved).items())),
            "resolution_counts": dict(sorted(Counter(reason for _, reason in dev_resolved).items())),
            "by_observed_context": context_breakdown(keys["dev"], actual, global_dev, adaptive_dev),
        },
    }


def run(output, min_count):
    features, samples = load_samples(("calibration", "dev"), include_context=True)
    config = read_json(ROOT / "audit" / "flow_schema.json")["context"]
    allowed_groups = set(config["port_groups_for_pilot"]) | {"other"}
    keys = {split: [context_key(*row[-3:-1], allowed_groups) for row in entry[0]]
            for split, entry in samples.items()}
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": DATASET,
        "evaluation_split": "dev",
        "target_calibration_fpr": ALPHA,
        "minimum_context_rows": min_count,
        "context_budget_rule": "Cap calibration alerts at the observed global count, preserving global fallback",
        "hierarchy": config["primary_hierarchy"],
        "samples": {split: entry[2] for split, entry in samples.items()},
        "models": {},
    }
    with (output / "thresholds.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("model", "requested_scope", "protocol", "dst_port_group", "calibration_rows", "own_threshold",
                         "applied_scope", "applied_protocol", "applied_port_group", "resolution",
                         "unadjusted_threshold_scaled", "threshold_scaled", "threshold_raw"))
        for name, directory in MODELS.items():
            model_report = compare(name, ROOT / "pilot" / directory, features, samples, keys, min_count, output, writer)
            report["models"][name] = model_report
            print(f"{name}: calibration {model_report['calibration']['context_alerts']} alerts, "
                  f"delta FPR {model_report['dev']['delta_fpr_pp']:+.4f} pp, "
                  f"delta Recall {model_report['dev']['delta_recall_pp']:+.4f} pp", flush=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "pilot" / "context_results")
    parser.add_argument("--min-count", type=int, default=MIN_COUNT)
    args = parser.parse_args()
    if args.min_count < 1:
        parser.error("--min-count must be positive")
    with threadpool_limits(limits=1):
        run(args.output, args.min_count)
