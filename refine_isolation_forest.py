"""Focused dev-only feature ablation for the weak 2018 Isolation Forest result."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from improve_models import SEEDS, fit_model, score, metrics
from pilot_explanations import HISTORY_FIELDS
from pilot_isolation_forest import ROOT, load_samples, read_json
from pilot_context_thresholds import context_key
from run_experiment import get_threshold_decisions, temporal_blocks, bootstrap_summary, discordant, write_json


VARIANTS = {
    "history_only": list(HISTORY_FIELDS),
    "history_with_size": [*HISTORY_FIELDS, "total_payload_bytes", "total_packets", "duration_us"],
}


def transform(samples, variant):
    result = {}
    for split, (rows, matrix, _) in samples.items():
        history = np.asarray([row[-3:] for row in rows], dtype=np.float32)
        result[split] = history if variant == "history_only" else np.column_stack((history, matrix[:,3]+matrix[:,4], matrix[:,1]+matrix[:,2], matrix[:,0]))
    return result


def run(folder=None, base_folder=None):
    folder = folder or ROOT / "improvements/isolation_refinement_2018_corrected"
    base_folder = base_folder or ROOT / "improvements/2018_corrected"
    folder.mkdir(parents=True, exist_ok=True)
    config = {"dataset":"2018_corrected", "variants":VARIANTS, "seeds":list(SEEDS),
              "selection":"Compare mean dev Recall then AP with the already saved 11-feature candidate",
              "status":"Exploratory additional feature ablation after original and first-refinement test inspection; no confirmatory claim",
              "model":{"n_estimators":300,"max_samples":1024},"alpha":0.01,"min_count":1000}
    write_json(folder/"config.json",config)
    base, samples = load_samples(("train","calibration","dev","test"),dataset="2018_corrected",include_context=True,extra_fields=HISTORY_FIELDS,
                                 sample_counts={"train":50000,"calibration":50000,"dev":100000,"test":500000})
    groups=set(read_json(ROOT/"audit/flow_schema.json")["context"]["port_groups_for_pilot"])|{"other"}
    keys={split:[context_key(*row[12:14],groups) for row in samples[split][0]] for split in ("calibration","dev","test")}
    actual={split:np.asarray([row[3] for row in samples[split][0]],dtype=bool) for split in ("dev","test")}
    candidates={"history_log_11":read_json(base_folder/"selection.json")["isolation_forest"]["dev_candidates"]["history_log"]}
    for variant in VARIANTS:
        inputs=transform(samples,variant)
        runs=[]
        for seed in SEEDS:
            checkpoint=folder/f"{variant}_{seed}.joblib"
            receipt=folder/f"{variant}_{seed}.json"
            if checkpoint.exists() and receipt.exists():
                runs.append(read_json(receipt)); continue
            bundle,_=fit_model("isolation_forest",seed,inputs["train"],[row[14] for row in samples["train"][0]])
            cal=score(bundle,inputs["calibration"],"isolation_forest")
            dev=score(bundle,inputs["dev"],"isolation_forest")
            g,c,_,calibration=get_threshold_decisions(cal,dev,{"calibration":keys["calibration"],"test":keys["dev"]},0.01,1000)
            receipt_value={"seed":seed,"variant":variant,"global":metrics(actual["dev"],dev,g,samples["dev"][0]),"calibration":calibration}
            bundle["features"]=VARIANTS[variant]
            joblib.dump(bundle,checkpoint,compress=3)
            write_json(receipt,receipt_value)
            runs.append(receipt_value)
            print(variant,seed,"dev Recall",receipt_value["global"]["recall"],flush=True)
        candidates[variant]={"mean_recall":float(np.mean([r["global"]["recall"] for r in runs])),"mean_ap":float(np.mean([r["global"]["average_precision"] for r in runs]))}
    chosen=max(candidates,key=lambda key:(candidates[key]["mean_recall"],candidates[key]["mean_ap"]))
    selection={"chosen":chosen,"dev_candidates":candidates}
    write_json(folder/"selection.json",selection)
    if chosen=="history_log_11":
        write_json(folder/"summary.json",{"config":config,"selection":selection,"outcome":"Existing 11-feature candidate retained; no extra test scoring"})
        return
    inputs=transform(samples,chosen)
    _,assignments,weights=temporal_blocks([row[14] for row in samples["test"][0]],30,2000,1729)
    counts=np.column_stack([np.bincount(assignments[mask],minlength=weights.shape[1]) for mask in (~actual["test"],actual["test"])])
    runs=[]
    for seed in SEEDS:
        bundle=joblib.load(folder/f"{chosen}_{seed}.joblib")
        cal=score(bundle,inputs["calibration"],"isolation_forest")
        raw=score(bundle,inputs["test"],"isolation_forest")
        g,c,_,calibration=get_threshold_decisions(cal,raw,keys,0.01,1000)
        delta=c.astype(np.int8)-g.astype(np.int8)
        blocks=np.column_stack([np.bincount(assignments[mask],weights=delta[mask],minlength=weights.shape[1]) for mask in (~actual["test"],actual["test"])])
        value={"seed":seed,"variant":chosen,"global":metrics(actual["test"],raw,g,samples["test"][0]),"context":metrics(actual["test"],raw,c,samples["test"][0]),"calibration":calibration,"block_deltas":blocks.tolist(),"mcnemar_benign":discordant(g[~actual["test"]],c[~actual["test"]])}
        write_json(folder/f"test_{seed}.json",value)
        runs.append(value)
        print(chosen,seed,"test Recall",value["global"]["recall"],value["context"]["recall"],flush=True)
    means={method:{key:float(np.mean([r[method][key] for r in runs])) for key in ("fpr","recall","precision","f1","roc_auc","average_precision","pr_auc_trapezoid","accuracy")} for method in ("global","context")}
    write_json(folder/"summary.json",{"config":config,"selection":selection,"samples":{k:v[2] for k,v in samples.items()},"means":means,"tests":bootstrap_summary(runs,weights,counts,2.0)})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--base-folder",type=Path)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.output, args.base_folder)
