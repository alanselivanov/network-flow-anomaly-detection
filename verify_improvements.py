"""Replay selected checkpoints and independently check causal history features."""
import csv
import hashlib
import json
from importlib.metadata import version

import duckdb
import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from improve_models import matrices, metrics, score
from pilot_explanations import HISTORY_FIELDS
from pilot_isolation_forest import ROOT, load_samples, read_json
from pilot_context_thresholds import context_key
from run_experiment import get_threshold_decisions, write_json
from verify_experiment import compare_values, fingerprint


def causal_history(dataset):
    """Independent self-join, not the preparation window implementation."""
    manifest = read_json(ROOT / "data/prepared" / dataset / "dataset_report.json")
    selected_days = [manifest["days"][0], next(day for day in manifest["days"] if day["split"] == "test")]
    checked = []
    with duckdb.connect(config={"threads": 4, "memory_limit": "2GB"}) as db:
        for day in selected_days:
            path = (ROOT / day["parquet"]).as_posix().replace("'", "''")
            query = f"""
                WITH chosen AS (
                    SELECT * FROM read_parquet('{path}')
                    ORDER BY prior_flow_count DESC, source_row LIMIT 4
                ), independent AS (
                    SELECT a.source_row,
                           count(b.source_row) AS prior_flow_count,
                           count(DISTINCT b.dst_ip) AS unique_dst_ip_count,
                           count(DISTINCT b.dst_port) FILTER (WHERE b.dst_port BETWEEN 1 AND 65535) AS unique_dst_port_count
                    FROM chosen a LEFT JOIN read_parquet('{path}') b
                      ON a.src_ip=b.src_ip
                     AND b.flow_end_proxy_utc >= a.flow_end_proxy_utc - INTERVAL 60 SECOND
                     AND b.flow_end_proxy_utc < a.flow_end_proxy_utc
                    GROUP BY a.source_row
                )
                SELECT a.source_row, a.prior_flow_count, a.unique_dst_ip_count, a.unique_dst_port_count,
                       b.prior_flow_count, b.unique_dst_ip_count, b.unique_dst_port_count
                FROM chosen a JOIN independent b USING (source_row)
                ORDER BY a.source_row
            """
            for row in db.sql(query).fetchall():
                if row[1:4] != row[4:7]:
                    raise ValueError(f"History mismatch {dataset} {day['source_file']} {row}")
                checked.append({"source_file": day["source_file"], "source_row": row[0],
                                "counts": list(row[1:4])})
    return checked


def verify(dataset):
    folder = ROOT / "improvements" / dataset
    summary = read_json(folder / "summary.json")
    baseline_folder = "results" if dataset == "2018_corrected" else "results_2017"
    baseline = read_json(ROOT / "experiment" / baseline_folder / "summary.json")
    for split in ("train", "calibration", "test"):
        assert summary["samples"][split]["sample_keys_sha256"] == baseline["samples"][split]["sample_keys_sha256"]
    base, samples = load_samples(("calibration", "test"), dataset=dataset, include_context=True,
                                extra_fields=HISTORY_FIELDS, sample_counts=summary["config"]["sample_counts"])
    meta = 4 + len(base)
    groups = set(read_json(ROOT / "audit/flow_schema.json")["context"]["port_groups_for_pilot"]) | {"other"}
    keys = {split: [context_key(*row[meta:meta+2], groups) for row in samples[split][0]]
            for split in samples}
    actual = np.asarray([row[3] for row in samples["test"][0]], dtype=bool)
    rows = []
    for name, selected in summary["models"].items():
        variant = selected["selection"]["chosen"]
        candidates = selected["selection"]["dev_candidates"]
        assert variant == max(candidates, key=lambda key: (candidates[key]["mean_recall"], candidates[key]["mean_ap"]))
        inputs = matrices(samples, 11 if variant == "history_log" else 8)
        for seed in summary["config"]["seeds"]:
            result = read_json(folder / f"{name}_test_{seed}.json")
            assert result["calibration"]["context_alerts"] <= result["calibration"]["global_alerts"] <= 500
            for method in ("global", "context"):
                values = result[method]
                tn, fp, fn, tp = (values["confusion"][key] for key in ("tn", "fp", "fn", "tp"))
                assert tn + fp + fn + tp == 500000
                assert fn + tp == summary["samples"]["test"]["attack_rows"]
                assert all(np.isfinite(values[key]) for key in ("fpr", "recall", "precision", "f1", "roc_auc", "average_precision"))
                rows.append({"dataset": dataset, "model": name, "variant": variant, "seed": seed,
                             "threshold": method, **{key:values[key] for key in ("fpr","recall","precision","f1","roc_auc","average_precision","pr_auc_trapezoid","accuracy")}})
            # Replay one checkpoint per model and dataset; all receipts checked above.
            if seed == 42:
                bundle = joblib.load(folder / f"{name}_{variant}_{seed}.joblib")
                assert bundle["features"] == (base + list(HISTORY_FIELDS) if variant == "history_log" else base)
                cal = score(bundle, inputs["calibration"], name)
                test = score(bundle, inputs["test"], name)
                assert np.isfinite(cal).all() and np.isfinite(test).all()
                global_alert, context_alert, _, calibration = get_threshold_decisions(cal, test, keys, 0.01, 1000)
                compare_values(result["calibration"], calibration, f"{dataset}/{name}/calibration")
                for method, prediction in (("global", global_alert), ("context", context_alert)):
                    repeated = metrics(actual, test, prediction, samples["test"][0])
                    compare_values(result[method], repeated, f"{dataset}/{name}/{method}")
        print(dataset, name, "checkpoint replay and receipts passed", flush=True)
    if dataset == "2018_corrected":
        from refine_isolation_forest import transform
        focused=ROOT/"improvements/isolation_refinement_2018_corrected"
        refined=read_json(focused/"summary.json")
        variant=refined["selection"]["chosen"]
        if variant!="history_log_11":
            inputs=transform(samples,variant)
            for seed in summary["config"]["seeds"]:
                result=read_json(focused/f"test_{seed}.json")
                assert result["calibration"]["context_alerts"] <= result["calibration"]["global_alerts"] <=500
                for method in ("global","context"):
                    rows.append({"dataset":dataset,"model":"isolation_forest_focused","variant":variant,"seed":seed,"threshold":method,
                                 **{key:result[method][key] for key in ("fpr","recall","precision","f1","roc_auc","average_precision","pr_auc_trapezoid","accuracy")}})
                if seed==42:
                    bundle=joblib.load(focused/f"{variant}_{seed}.joblib")
                    cal=score(bundle,inputs["calibration"],"isolation_forest")
                    test=score(bundle,inputs["test"],"isolation_forest")
                    g,c,_,calibration=get_threshold_decisions(cal,test,keys,0.01,1000)
                    compare_values(result["calibration"],calibration,"focused/calibration")
                    for method,prediction in (("global",g),("context",c)):
                        compare_values(result[method],metrics(actual,test,prediction,samples["test"][0]),"focused/"+method)
            print(dataset,"focused isolation forest checkpoint replay passed",flush=True)
    return rows, {"sample_keys_match_original": True, "replayed_seeds": [42],
                  "receipt_seeds_checked": summary["config"]["seeds"],
                  "history_self_join_checks": causal_history(dataset)}


def main():
    all_rows, checks = [], {}
    for dataset in ("2018_corrected", "2017_corrected"):
        rows, checks[dataset] = verify(dataset)
        all_rows.extend(rows)
    with (ROOT / "improvements/metrics_by_seed.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    paths = [ROOT / "improve_models.py", ROOT / "verify_improvements.py", ROOT / "refine_isolation_forest.py",
             *sorted((ROOT / "improvements").glob("*/*.json")), *sorted((ROOT / "improvements").glob("*/*.joblib"))]
    write_json(ROOT / "improvements/verification.json", {
        "checks": checks,
        "scope": "Saved model replay for seed 42, arithmetic and budgets for all five seeds; not a fresh retraining replay",
        "versions": {name:version(name) for name in ("numpy","scipy","scikit-learn","duckdb","joblib","threadpoolctl")},
        "files": [fingerprint(path) for path in paths],
    })


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
