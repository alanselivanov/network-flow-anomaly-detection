"""Verify both experiment replays and index the reproducibility files."""

import argparse
import csv
import hashlib
import math
import platform
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np

from download_data import verify_archive
from pilot_context_thresholds import MODELS
from pilot_isolation_forest import ROOT, read_json
from run_experiment import METRICS, write_json


EXPERIMENT = ROOT / "experiment"
RELEASES = {"2018_corrected": "results", "2017_corrected": "results_2017"}
NONDETERMINISTIC_TIMES = {"fit_seconds", "score_seconds", "explanation_seconds"}


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
            "sha256": digest.hexdigest()}


def compare_values(reference, replay, location):
    if isinstance(reference, dict):
        if not isinstance(replay, dict) or reference.keys() != replay.keys():
            raise ValueError(f"Field mismatch at {location}")
        for key, value in reference.items():
            compare_values(value, replay[key], f"{location}.{key}")
    elif isinstance(reference, list):
        if not isinstance(replay, list) or len(reference) != len(replay):
            raise ValueError(f"Length mismatch at {location}")
        for index, (left, right) in enumerate(zip(reference, replay, strict=True)):
            compare_values(left, right, f"{location}[{index}]")
    elif isinstance(reference, float) and isinstance(replay, (float, int)):
        if not math.isclose(reference, replay, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"Numeric mismatch at {location}: {reference} vs {replay}")
    elif type(reference) is not type(replay) or reference != replay:
        raise ValueError(f"Value mismatch at {location}: {reference} vs {replay}")


def compare_weights(reference_path, replay_path, name):
    reference, replay = joblib.load(reference_path), joblib.load(replay_path)
    if reference["features"] != replay["features"]:
        raise ValueError(f"Feature order differs in {reference_path.name}")
    left, right = reference["model"], replay["model"]
    compare_values(left.get_params(), right.get_params(), reference_path.name)
    if name == "isolation_forest":
        np.testing.assert_array_equal(left.max_samples_, right.max_samples_)
        for a, b in zip(left.estimators_features_, right.estimators_features_, strict=True):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(left.estimators_, right.estimators_, strict=True):
            for field in ("children_left", "children_right", "feature", "threshold", "n_node_samples"):
                np.testing.assert_array_equal(getattr(a.tree_, field), getattr(b.tree_, field))
    else:
        for a, b in zip([*left.coefs_, *left.intercepts_], [*right.coefs_, *right.intercepts_], strict=True):
            np.testing.assert_array_equal(a, b)
        for field in ("mean_", "scale_"):
            np.testing.assert_array_equal(getattr(reference["scaler"], field), getattr(replay["scaler"], field))


def verify_replay(dataset, reference, replay, config_path):
    config = read_json(config_path)
    if config["dataset"] != dataset or any(read_json(path / "config.json") != config for path in (reference, replay)):
        raise ValueError(f"Configuration mismatch for {dataset}")
    summary = read_json(reference / "summary.json")
    rerun = read_json(replay / "summary.json")
    for record in (summary, rerun):
        # The first 2018 report predates the dataset field and used a different scope label.
        if record.get("dataset", dataset) != dataset:
            raise ValueError(f"Wrong dataset in {dataset} summary")
    compare_values({k: v for k, v in summary.items() if k not in {"scope", "dataset"}},
                   {k: v for k, v in rerun.items() if k not in {"scope", "dataset"}}, f"{dataset}/summary")
    outputs = ["metrics_by_seed.csv", "controlled_cases.csv"]
    for filename in outputs:
        if (reference / filename).read_bytes() != (replay / filename).read_bytes():
            raise ValueError(f"CSV differs on replay: {dataset}/{filename}")
    for name in MODELS:
        for seed in config["seeds"]:
            stem = f"{name}_{seed}"
            original = read_json(reference / f"{stem}.json")
            repeated = read_json(replay / f"{stem}.json")
            compare_values({k: v for k, v in original.items() if k not in NONDETERMINISTIC_TIMES},
                           {k: v for k, v in repeated.items() if k not in NONDETERMINISTIC_TIMES},
                           f"{dataset}/{stem}")
            compare_weights(reference / f"{stem}.joblib", replay / f"{stem}.joblib", name)
    print(f"{dataset}: both CSV files, reports and {len(MODELS) * len(config['seeds'])} models matched", flush=True)
    return summary, {"exact_csv": outputs, "verified_models": len(MODELS) * len(config["seeds"]),
                     "sample_keys_sha256": {split: entry["sample_keys_sha256"]
                                            for split, entry in summary["samples"].items()}}


def verify_data(dataset, audit):
    archive = ROOT / "data" / "raw" / audit["url"].rsplit("/", 1)[-1]
    verify_archive(archive, audit)
    manifest_path = ROOT / "data" / "prepared" / dataset / "dataset_report.json"
    manifest = read_json(manifest_path)
    audited_members = {entry["name"]: entry["crc32"] for entry in audit["files"]}
    prepared_members = {entry["source_file"]: entry["source_crc32"] for entry in manifest["days"]}
    if not manifest["complete"] or manifest["dataset"] != dataset or audited_members != prepared_members:
        raise ValueError(f"Prepared days disagree with the source archive for {dataset}")
    data_files = []
    for day in manifest["days"]:
        path = ROOT / day["parquet"]
        if path.stat().st_size != day["parquet_bytes"]:
            raise ValueError(f"Prepared file size differs: {path}")
        data_files.append(fingerprint(path))
    print(f"{dataset}: checksumming archive and {len(data_files)} prepared days", flush=True)
    return {"source_url": audit["url"], "archive": fingerprint(archive),
            "prepared_manifest": fingerprint(manifest_path), "parquet": data_files}


def write_comparison(summaries, path):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("dataset", "model", "test_rows", "test_attack_rows",
                         *(f"{method}_{metric}" for method in ("global", "context") for metric in METRICS),
                         "delta_fpr_pp", "delta_fpr_ci95_low_pp", "delta_fpr_ci95_high_pp",
                         "delta_recall_pp", "delta_recall_ci95_low_pp", "delta_recall_ci95_high_pp",
                         "hypothesis_supported"))
        for dataset, summary in summaries.items():
            sample = summary["samples"]["test"]
            for name, result in summary["models"].items():
                fpr, recall = result["tests"]["fpr"], result["tests"]["recall"]
                writer.writerow((dataset, name, sample["rows"], sample["attack_rows"],
                                 *(result["means"][method][metric] for method in ("global", "context") for metric in METRICS),
                                 fpr["delta_pp"], *fpr["ci95_pp"], recall["delta_pp"], *recall["ci95_pp"],
                                 int(result["tests"]["hypothesis_supported"])))


def verify(replays):
    audit = read_json(ROOT / "audit" / "datasets.audit.json")["releases"]
    summaries, evidence = {}, {}
    artifact_paths = [ROOT / name for name in (
        "README.md", "requirements.txt", "pilot/requirements.txt", "download_data.py", "prepare_data.py",
        "audit/audit_datasets.py", "audit/datasets.audit.json", "audit/flow_schema.json", "pilot_isolation_forest.py",
        "pilot_autoencoder.py", "pilot_context_thresholds.py", "pilot_explanations.py",
        "run_experiment.py", "verify_experiment.py", "experiment/config.json",
        "experiment/config_2017.json", "experiment/README.md", "experiment/cicids2017.md",
        "pilot/README.md", "pilot/autoencoder.md", "pilot/context_thresholds.md", "pilot/explanations.md",
    )]
    for directory in ("results", "autoencoder_results", "context_results", "explanation_results"):
        artifact_paths.extend(sorted((ROOT / "pilot" / directory).glob("*")))
    for dataset, directory in RELEASES.items():
        config = EXPERIMENT / ("config.json" if dataset == "2018_corrected" else "config_2017.json")
        summaries[dataset], evidence[dataset] = verify_replay(dataset, EXPERIMENT / directory, replays[dataset], config)
        artifact_paths.extend(sorted((EXPERIMENT / directory).glob("*")))
    comparison = EXPERIMENT / "final_metrics.csv"
    write_comparison(summaries, comparison)
    artifact_paths.append(comparison)
    for dataset in RELEASES:
        evidence[dataset]["data"] = verify_data(dataset, audit[dataset])
    write_json(EXPERIMENT / "verification.json", {
        "status": "passed",
        "python": platform.python_version(),
        "platform": platform.system(),
        "dependencies": {name: version(name) for name in
                         ("numpy", "scipy", "scikit-learn", "duckdb", "joblib", "threadpoolctl")},
        "json_numeric_tolerance": 1e-12,
        "datasets": evidence,
        "files": [fingerprint(path) for path in artifact_paths if path.is_file()],
    })
    print("Verification passed. Saved experiment/final_metrics.csv and experiment/verification.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-2018", type=Path, default=ROOT / "data" / "work" / "reproduction-2018")
    parser.add_argument("--replay-2017", type=Path, default=ROOT / "data" / "work" / "reproduction-2017")
    args = parser.parse_args()
    verify({"2018_corrected": args.replay_2018, "2017_corrected": args.replay_2017})
