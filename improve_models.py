"""Compare predeclared feature improvements, selecting variants on dev before rescoring test."""

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, auc, precision_recall_curve
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from pilot_explanations import HISTORY_FIELDS
from pilot_isolation_forest import ROOT, evaluate, load_samples, read_json
from run_experiment import get_threshold_decisions, temporal_blocks, bootstrap_summary, discordant, write_json
from pilot_context_thresholds import context_key


VARIANTS = ("flow_log", "history_log")
SEEDS = (42, 43, 44, 45, 46)


def fit_model(name, seed, matrix, times, *, autoencoder_widths=(24, 12, 4, 12, 24)):
    order = np.asarray(times, dtype="datetime64[us]")
    cutoff = np.sort(order)[int(len(order) * 0.9)]
    fitting = order < cutoff
    if name == "isolation_forest":
        scaler = StandardScaler().fit(np.log1p(matrix))
        model = IsolationForest(n_estimators=300, max_samples=1024, random_state=seed, n_jobs=1)
        model.fit(scaler.transform(np.log1p(matrix)))
        return {"model": model, "scaler": scaler}, {}
    scaler = StandardScaler().fit(np.log1p(matrix[fitting]))
    train = scaler.transform(np.log1p(matrix[fitting]))
    validation = scaler.transform(np.log1p(matrix[~fitting]))
    model = MLPRegressor(hidden_layer_sizes=autoencoder_widths, random_state=seed, batch_size=512,
                         shuffle=False, learning_rate_init=0.001, alpha=0.0001)
    rng = np.random.default_rng(seed)
    best = float("inf")
    epoch_best = 0
    saved = None
    loss_history = []
    for epoch in range(1, 201):
        inputs = train[rng.permutation(len(train))]
        model.partial_fit(inputs, inputs)
        loss = float(np.mean((model.predict(validation) - validation) ** 2))
        loss_history.append(loss)
        if loss < best:
            best, epoch_best, saved = loss, epoch, deepcopy(model)
        if epoch - epoch_best >= 15:
            break
    return {"model": saved, "scaler": scaler}, {
        "fit_rows": int(fitting.sum()), "holdout_rows": int((~fitting).sum()),
        "cutoff": str(cutoff), "best_epoch": epoch_best, "epochs_run": epoch,
        "best_mse": best, "holdout_mse_history": loss_history}


def score(bundle, matrix, name):
    transformed = bundle["scaler"].transform(np.log1p(matrix))
    if name == "isolation_forest":
        return -bundle["model"].score_samples(transformed)
    return np.square(transformed - bundle["model"].predict(transformed), dtype=np.float64).mean(axis=1)


def metrics(actual, scores, prediction, rows):
    result = evaluate(actual, scores, prediction, [row[2] for row in rows])
    precision, recall, _ = precision_recall_curve(actual, scores)
    result["pr_auc_trapezoid"] = float(auc(recall, precision))
    result["accuracy"] = float(accuracy_score(actual, prediction))
    return result


def matrices(samples, count):
    return {split: np.column_stack((entry[1], np.asarray([row[-3:] for row in entry[0]], dtype=np.float32)))
            if count == 11 else entry[1] for split, entry in samples.items()}


def run(dataset, output=None):
    output = output or ROOT / "improvements" / dataset
    output.mkdir(parents=True, exist_ok=True)
    config = {"dataset": dataset, "variants": VARIANTS, "seeds": SEEDS,
              "sample_counts": {"train": 50000, "calibration": 50000, "dev": 100000, "test": 500000},
              "alpha": 0.01, "min_count": 1000, "selection": "Highest mean dev recall with global threshold, tie-break AP",
              "status": "Exploratory refinement following inspection of the original test results"}
    write_json(output / "config.json", config)
    base, samples = load_samples(("train", "calibration", "dev", "test"), dataset=dataset, include_context=True,
                                 extra_fields=HISTORY_FIELDS, sample_counts=config["sample_counts"])
    meta = 4 + len(base)
    groups = set(read_json(ROOT / "audit/flow_schema.json")["context"]["port_groups_for_pilot"]) | {"other"}
    keys = {split: [context_key(*row[meta:meta + 2], groups) for row in samples[split][0]]
            for split in ("calibration", "dev", "test")}
    dev_actual = np.asarray([row[3] for row in samples["dev"][0]], dtype=bool)
    test_actual = np.asarray([row[3] for row in samples["test"][0]], dtype=bool)
    times = [row[meta + 2] for row in samples["train"][0]]
    selection = {}
    for name in ("isolation_forest", "autoencoder"):
        candidates = {}
        for variant in VARIANTS:
            inputs = matrices(samples, 11 if variant == "history_log" else 8)
            runs = []
            for seed in SEEDS:
                checkpoint = output / f"{name}_{variant}_{seed}.joblib"
                receipt = output / f"{name}_{variant}_{seed}.json"
                if checkpoint.exists() and receipt.exists():
                    runs.append(read_json(receipt))
                    continue
                begin = perf_counter()
                bundle, training = fit_model(name, seed, inputs["train"], times)
                cal = score(bundle, inputs["calibration"], name)
                dev = score(bundle, inputs["dev"], name)
                g, c, _, calibration = get_threshold_decisions(
                    cal, dev, {"calibration":keys["calibration"],"test":keys["dev"]}, 0.01, 1000)
                result = {"seed":seed, "training":training, "global":metrics(dev_actual,dev,g,samples["dev"][0]),
                          "context":metrics(dev_actual,dev,c,samples["dev"][0]),"calibration":calibration,
                          "elapsed_seconds":perf_counter()-begin}
                runs.append(result)
                bundle["features"] = base + list(HISTORY_FIELDS) if variant=="history_log" else base
                joblib.dump(bundle, checkpoint, compress=3)
                write_json(receipt,result)
                print(dataset,name,variant,seed,"dev Recall",result["global"]["recall"],flush=True)
            candidates[variant] = {"mean_recall":float(np.mean([r["global"]["recall"] for r in runs])),
                                   "mean_ap":float(np.mean([r["global"]["average_precision"] for r in runs]))}
        chosen = max(candidates, key=lambda key: (candidates[key]["mean_recall"], candidates[key]["mean_ap"]))
        selection[name] = {"chosen":chosen,"dev_candidates":candidates}
    write_json(output/"selection.json",selection)
    _, assignments, weights = temporal_blocks([row[meta+2] for row in samples["test"][0]],30,2000,1729)
    class_counts = np.column_stack([np.bincount(assignments[mask],minlength=weights.shape[1])
                                   for mask in (~test_actual,test_actual)])
    summary = {}
    for name, selected in selection.items():
        chosen = selected["chosen"]
        inputs = matrices(samples,11 if chosen=="history_log" else 8)
        runs = []
        for seed in SEEDS:
            bundle=joblib.load(output/f"{name}_{chosen}_{seed}.joblib")
            cal=score(bundle,inputs["calibration"],name)
            raw=score(bundle,inputs["test"],name)
            g,c,limits,calibration=get_threshold_decisions(cal,raw,keys,0.01,1000)
            delta=c.astype(np.int8)-g.astype(np.int8)
            blocks=np.column_stack([np.bincount(assignments[mask],weights=delta[mask],minlength=weights.shape[1])
                                    for mask in (~test_actual,test_actual)])
            receipt={"seed":seed,"variant":chosen,"calibration":calibration,
                     "global":metrics(test_actual,raw,g,samples["test"][0]),
                     "context":metrics(test_actual,raw,c,samples["test"][0]),
                     "block_deltas":blocks.tolist(),"mcnemar_benign":discordant(g[~test_actual],c[~test_actual])}
            write_json(output/f"{name}_test_{seed}.json",receipt)
            runs.append(receipt)
            print(dataset,name,seed,"test Recall",receipt["global"]["recall"],receipt["context"]["recall"],flush=True)
        summary[name]={"selection":selected,"means":{method:{metric:float(np.mean([r[method][metric] for r in runs]))
                         for metric in ("fpr","recall","precision","f1","roc_auc","average_precision","pr_auc_trapezoid","accuracy")}
                          for method in ("global","context")},"tests":bootstrap_summary(runs,weights,class_counts,2.0)}
    write_json(output/"summary.json",{"config":config,"samples":{k:v[2] for k,v in samples.items()},"models":summary})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",choices=("2018_corrected","2017_corrected"),required=True)
    parser.add_argument("--output", type=Path, help="Use an empty folder for a fresh training replay")
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.dataset, args.output)
