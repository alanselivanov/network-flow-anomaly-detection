"""Explain saved alerts and check the explanation rules on controlled dev examples."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from pilot_autoencoder import prepare_inputs, reconstruction_errors
from pilot_context_thresholds import GLOBAL, MODELS, context_key, resolve_threshold, scope
from pilot_isolation_forest import ROOT, load_samples, read_json


TOP_K = 3
QUANTILES = (0.05, 0.50, 0.95)
HISTORY_FIELDS = ("prior_flow_count", "unique_dst_ip_count", "unique_dst_port_count")
VOLUME_FIELDS = {"fwd_payload_bytes", "bwd_payload_bytes", "packet_payload_mean_bytes"}
HISTORY_RULES = {
    "prior_flow_count": "connection_frequency",
    "unique_dst_ip_count": "destination_diversity",
    "unique_dst_port_count": "destination_diversity",
}
CONTROL_ROWS = 128


def local_diffi(model, matrix):
    """Average short-path weights over feature splits, as in Carletti et al."""
    depth_limit = math.ceil(math.log2(model.max_samples_))
    importance = np.zeros(matrix.shape, dtype=np.float64)
    counts = np.zeros(matrix.shape, dtype=np.int64)
    if not len(matrix) or depth_limit == 0:
        return importance
    for tree, feature_ids in zip(model.estimators_, model.estimators_features_, strict=True):
        path = tree.decision_path(matrix[:, feature_ids])
        depth = np.diff(path.indptr) - 1
        nodes = tree.tree_.feature[path.indices]
        split = nodes >= 0
        row_index = np.repeat(np.arange(len(matrix)), depth + 1)[split]
        feature_index = feature_ids[nodes[split]]
        weight = 1.0 / depth[row_index] - 1.0 / depth_limit
        np.add.at(importance, (row_index, feature_index), weight)
        np.add.at(counts, (row_index, feature_index), 1)
    return np.divide(importance, counts, out=importance, where=counts > 0)


def profile_groups(keys, matrix, minimum):
    indices = defaultdict(list)
    for index, (protocol, group) in enumerate(keys):
        if protocol is not None:
            indices[(protocol, None)].append(index)
        if group is not None:
            indices[(protocol, group)].append(index)
    counts = {GLOBAL: len(matrix), **{key: len(group) for key, group in indices.items()}}
    profiles = {GLOBAL: np.quantile(matrix, QUANTILES, axis=0)}
    profiles.update({key: np.quantile(matrix[group], QUANTILES, axis=0)
                     for key, group in indices.items() if len(group) >= minimum})
    return profiles, counts


def evidence(field, value, band):
    low, median, high = band
    return {
        "feature": field, "value": float(value), "p05": float(low),
        "median": float(median), "p95": float(high),
        "direction": "below" if value < low else "above" if value > high else "within",
    }


def explain(values, attribution, history, features, bands):
    order = np.argsort(-attribution, kind="stable")
    top = []
    categories = []
    for index in [index for index in order if attribution[index] > 0][:TOP_K]:
        name = features[index]
        record = evidence(name, values[index], bands[:, index])
        record["importance"] = float(attribution[index])
        top.append(record)
        if record["direction"] != "within":
            category = "payload_volume" if name in VOLUME_FIELDS else "packet_dynamics"
            if category not in categories:
                categories.append(category)
    observations = []
    for index, name in enumerate(HISTORY_FIELDS):
        record = evidence(name, history[index], bands[:, len(features) + index])
        if record["direction"] == "above":
            record["category"] = HISTORY_RULES[name]
            observations.append(record)
    return {"categories": categories, "top_features": top, "history_observations": observations}


def model_evidence(name, bundle, matrix, indices):
    if name == "isolation_forest":
        scores = -bundle["model"].score_samples(matrix)
        attribution = local_diffi(bundle["model"], matrix[indices])
    else:
        inputs = prepare_inputs(matrix, bundle["scaler"])
        errors = reconstruction_errors(bundle["model"], inputs)
        scores, attribution = errors.mean(axis=1), errors[indices]
    return scores, attribution


def load_predictions(directory, name, rows):
    with (directory / f"{name}_predictions.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    if len(records) != len(rows):
        raise ValueError("Saved alert file and development sample differ in length")
    for record, row in zip(records, rows, strict=True):
        observed = (record["source_file"], int(record["source_row"]), record["label_raw"], bool(int(record["is_attack"])))
        if observed != row[:4]:
            raise ValueError("Saved predictions are out of sync with development rows")
    return records


def controlled_inputs(features, rows, matrix, count=CONTROL_ROWS):
    column = {name: index for index, name in enumerate(features)}
    original_packets = matrix[:, column["fwd_packets"]] + matrix[:, column["bwd_packets"]]
    original_bytes = matrix[:, column["fwd_payload_bytes"]] + matrix[:, column["bwd_payload_bytes"]]
    duration = matrix[:, column["duration_us"]]
    benign = np.asarray([not row[3] for row in rows])
    eligible = benign & (original_packets >= 2) & (original_bytes > 0) & (duration >= 100) & (duration <= 6_000_000)
    indices = np.flatnonzero(eligible)[:count]
    if len(indices) != count:
        raise ValueError("Not enough development examples for the controlled scenarios")
    volume = matrix[indices].copy()
    for feature in ("fwd_packets", "bwd_packets", "fwd_payload_bytes", "bwd_payload_bytes", "duration_us"):
        volume[:, column[feature]] *= 20
    volume[:, column["flow_iat_mean_us"]] = volume[:, column["duration_us"]] / (20 * original_packets[indices] - 1)
    fast = matrix[indices].copy()
    fast[:, column["duration_us"]] = np.rint(duration[indices] / 10)
    factor = fast[:, column["duration_us"]] / duration[indices]
    for feature in ("flow_iat_mean_us", "flow_iat_std_us"):
        fast[:, column[feature]] *= factor
    return indices, {"payload_volume": volume, "packet_dynamics": fast}


def check_controls(name, bundle, indices, scenarios, predictions, histories, selected_profiles, profiles, features, scaling, writer):
    summaries = {}
    for expected, synthetic in scenarios.items():
        scores, contributions = model_evidence(name, bundle, synthetic, np.arange(len(indices)))
        summary = Counter({"rows": len(indices)})
        for index, values, score, attribution in zip(indices, synthetic, scores, contributions, strict=True):
            record = predictions[index]
            threshold = float(record["context_threshold_scaled"])
            score = (float(score) - scaling["median"]) / scaling["scale"]
            explanation = explain(values, attribution, histories[index], features, profiles[selected_profiles[index]])
            alert = score > threshold
            original_alert = record["context_alert"] == "1"
            hit = alert and expected in explanation["categories"]
            summary.update({"original_alerts": int(original_alert), "alerts": int(alert),
                            "new_alerts": int(alert and not original_alert), "expected_category_with_alert": int(hit)})
            writer.writerow((name, expected, record["source_file"], record["source_row"], int(original_alert),
                             score, threshold, int(alert), "|".join(explanation["categories"]), int(hit)))
        summaries[expected] = dict(summary)
    return summaries


def check_history_rules(fields, calibration, profiles):
    """Exercise the diagnostic rules with synthetic counts out of the normal range."""
    values = calibration[0]
    band = profiles[GLOBAL]
    typical = np.floor(band[1, len(fields):])
    limits = band[2, len(fields):]
    frequency = typical.copy()
    frequency[0] = max(int(limits[0]) + 1, frequency[1], frequency[2])
    diversity = typical.copy()
    diversity[1:] = np.floor(limits[1:]) + 1
    diversity[0] = max(diversity)
    output = {}
    for category, counts in (("connection_frequency", frequency), ("destination_diversity", diversity)):
        result = explain(values, np.zeros(len(fields)), counts, fields, band)
        output[category] = {
            "input_counts": dict(zip(HISTORY_FIELDS, map(int, counts), strict=True)),
            "observations": result["history_observations"],
        }
        if not any(item["category"] == category for item in result["history_observations"]):
            raise ValueError(f"Controlled history check failed for {category}")
    return output


def run(output):
    context_directory = ROOT / "pilot" / "context_results"
    reference = read_json(context_directory / "metrics.json")
    features, samples = load_samples(("calibration", "dev"), include_context=True, extra_fields=HISTORY_FIELDS)
    sample_info = {split: entry[2] for split, entry in samples.items()}
    if sample_info != reference["samples"]:
        raise ValueError("Explanation data differ from the saved calibration and development samples")
    config = read_json(ROOT / "audit" / "flow_schema.json")["context"]
    allowed = set(config["port_groups_for_pilot"]) | {"other"}
    keys = {split: [context_key(*row[4 + len(features):6 + len(features)], allowed) for row in entry[0]]
            for split, entry in samples.items()}
    histories = {split: np.asarray([row[-len(HISTORY_FIELDS):] for row in entry[0]], dtype=np.float64)
                 for split, entry in samples.items()}
    if any((~np.isfinite(values) | (values < 0)).any() for values in histories.values()):
        raise ValueError("History counts must be finite and nonnegative")
    cal_matrix = samples["calibration"][1]
    profiles, counts = profile_groups(keys["calibration"], np.column_stack((cal_matrix, histories["calibration"])),
                                      reference["minimum_context_rows"])
    profile_keys = [resolve_threshold(key, profiles, counts)[0] for key in keys["dev"]]
    rows, dev_matrix, _ = samples["dev"]
    indices, scenarios = controlled_inputs(features, rows, dev_matrix)
    output.mkdir(parents=True, exist_ok=True)
    bands = [{"scope": scope(key), "protocol": key[0], "dst_port_group": key[1], "calibration_rows": counts[key],
              "features": {name: evidence(name, values[1], values)
                           for name, values in zip((*features, *HISTORY_FIELDS), profile.T, strict=True)}}
             for key, profile in profiles.items()]
    (output / "profiles.json").write_text(json.dumps(bands, indent=2) + "\n", encoding="utf-8")
    report = {"samples": sample_info, "top_k": TOP_K, "quantiles": QUANTILES,
              "history_rule_checks": check_history_rules(features, cal_matrix, profiles),
              "models": {}}
    with ((output / "alerts.csv").open("w", encoding="utf-8", newline="") as alerts,
          (output / "alert_evidence.jsonl").open("w", encoding="utf-8") as details,
          (output / "controlled_cases.csv").open("w", encoding="utf-8", newline="") as controls):
        table, control_table = csv.writer(alerts), csv.writer(controls)
        table.writerow(("model", "source_file", "source_row", "label_raw", "is_attack", "global_alert",
                        "context_unadjusted_alert", "context_alert", "score_scaled", "context_threshold_scaled",
                        "threshold_scope", "profile_scope", "profile_protocol", "profile_port_group",
                        "primary_category", "additional_categories", "history_observations", "top_features"))
        control_table.writerow(("model", "scenario", "source_file", "source_row", "original_alert",
                                "score_scaled", "context_threshold_scaled", "alert", "categories", "expected_category_with_alert"))
        for name, directory in MODELS.items():
            predictions = load_predictions(context_directory, name, rows)
            bundle = joblib.load(ROOT / "pilot" / directory / "model.joblib")
            if bundle["features"] != features:
                raise ValueError("Model feature order differs from the input")
            alert_fields = ("global_alert", "context_unadjusted_alert", "context_alert")
            selected = [index for index, record in enumerate(predictions) if any(record[field] == "1" for field in alert_fields)]
            scores, contributions = model_evidence(name, bundle, dev_matrix, selected)
            if not np.array_equal(scores, np.asarray([float(record["raw_score"]) for record in predictions])):
                raise ValueError(f"Saved {name} predictions differ from the loaded model")
            category_counts = Counter()
            summary = Counter({"alerts_explained_union": len(selected), "context_alerts": 0,
                               "context_alerts_with_category": 0, "context_alerts_with_history_observation": 0,
                               "attack_alerts_context": 0, "dos_hulk_alerts_with_packet_dynamics": 0})
            for index, importance in zip(selected, contributions, strict=True):
                record = predictions[index]
                key = profile_keys[index]
                result = explain(dev_matrix[index], importance, histories["dev"][index], features, profiles[key])
                categories = result["categories"]
                primary, *additional = categories or ["unassigned"]
                if record["context_alert"] == "1":
                    summary["context_alerts"] += 1
                    summary["context_alerts_with_category"] += bool(categories)
                    summary["context_alerts_with_history_observation"] += bool(result["history_observations"])
                    if record["is_attack"] == "1":
                        summary["attack_alerts_context"] += 1
                    if record["label_raw"] == "DoS Hulk" and "packet_dynamics" in categories:
                        summary["dos_hulk_alerts_with_packet_dynamics"] += 1
                    category_counts[primary] += 1
                table.writerow((name, record["source_file"], record["source_row"], record["label_raw"],
                                record["is_attack"], *(record[field] for field in alert_fields), record["scaled_score"],
                                record["context_threshold_scaled"], record["threshold_scope"], scope(key), *key, primary,
                                "|".join(additional), "|".join(item["feature"] for item in result["history_observations"]),
                                "|".join(item["feature"] for item in result["top_features"])))
                details.write(json.dumps({"model": name, **record, "profile_scope": scope(key),
                                          "profile_protocol": key[0], "profile_port_group": key[1], **result}) + "\n")
            model_report = reference["models"][name]
            experiments = check_controls(name, bundle, indices, scenarios, predictions, histories["dev"],
                                         profile_keys, profiles, features, model_report["score_scaling"], control_table)
            report["models"][name] = {**summary, "context_primary_categories": dict(category_counts),
                                      "controlled_scenarios": experiments}
            print(name, dict(summary), experiments, flush=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "pilot" / "explanation_results")
    with threadpool_limits(limits=1):
        run(parser.parse_args().output)
