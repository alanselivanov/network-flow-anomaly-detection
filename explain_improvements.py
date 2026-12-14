"""Explain refined models with their actual features and test feature-space controls."""
import csv
import json
from collections import Counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from improve_models import score, matrices, SEEDS
from pilot_explanations import HISTORY_FIELDS, VOLUME_FIELDS, HISTORY_RULES, local_diffi, profile_groups, controlled_inputs
from pilot_context_thresholds import context_key, resolve_threshold
from pilot_isolation_forest import ROOT, load_samples, read_json
from run_experiment import get_threshold_decisions, stability, write_json


def contributions(bundle, inputs, name):
    transformed=bundle["scaler"].transform(np.log1p(inputs))
    if name=="isolation_forest":
        return local_diffi(bundle["model"],transformed)
    errors=np.square(transformed-bundle["model"].predict(transformed),dtype=np.float64)
    np.testing.assert_allclose(errors.mean(axis=1),score(bundle,inputs,name),rtol=0,atol=0)
    return errors


def explain_one(values, importance, features, all_features, band):
    order=[int(i) for i in np.argsort(-importance,kind="stable") if importance[i]>0][:3]
    categories=[]
    top=[]
    for i in order:
        field=features[i]
        column=all_features.index(field)
        low,median,high=map(float,band[:,column])
        value=float(values[i])
        direction="above" if value>high else "below" if value<low else "within"
        category=None
        if field in HISTORY_RULES:
            if direction=="above": category=HISTORY_RULES[field]
        elif direction!="within":
            category="payload_volume" if field in VOLUME_FIELDS else "packet_dynamics"
        top.append({"feature":field,"raw_value":value,"importance":float(importance[i]),"p05":low,"median":median,"p95":high,"direction":direction})
        if category and category not in categories: categories.append(category)
    return {"categories":categories,"top_features":top}


def run(dataset):
    folder=ROOT/"improvements"/f"explanations_{dataset}"
    folder.mkdir(parents=True,exist_ok=True)
    features,samples=load_samples(("calibration","test"),dataset=dataset,include_context=True,extra_fields=HISTORY_FIELDS,
                                 sample_counts={"calibration":50000,"test":50000})
    full_features=features+list(HISTORY_FIELDS)
    full=matrices(samples,11)
    groups=set(read_json(ROOT/"audit/flow_schema.json")["context"]["port_groups_for_pilot"])|{"other"}
    keys={split:[context_key(*row[12:14],groups) for row in samples[split][0]] for split in samples}
    profiles,counts=profile_groups(keys["calibration"],full["calibration"],1000)
    resolved=[resolve_threshold(key,profiles,counts)[0] for key in keys["test"]]
    control_indices,scenarios=controlled_inputs(full_features,samples["test"][0],full["test"],128)
    # Controls modify feature vectors, not packet traces or measured compromise labels.
    for category in ("connection_frequency","destination_diversity"):
        values=full["test"][control_indices].copy()
        for j,index in enumerate(control_indices):
            high=profiles[resolved[index]][2]
            if category=="connection_frequency":
                values[j,8]=max(float(values[j,8])*20,float(high[8])+1,10000,float(values[j,9]),float(values[j,10]))
            else:
                values[j,9]=max(float(values[j,9])*20,float(high[9])+1,100)
                values[j,10]=min(65535,max(float(values[j,10])*20,float(high[10])+1,100))
                values[j,8]=max(values[j,8],values[j,9],values[j,10])
        scenarios[category]=values
    original=ROOT/"improvements"/dataset
    summary={"dataset":dataset,"cohort":samples["test"][2],"interpretation":"Top-three positive model attributions plus raw contextual p05/p95 evidence; unassigned allowed. Descriptive compatibility is not causal explanation accuracy.",
             "controls":"128 held-out benign feature vectors per scenario; synthetic feature-space checks, not injected packet traces", "models":{}}
    expected={"2018_corrected":{"DDoS-HOIC":{"connection_frequency","packet_dynamics"},"DDoS-LOIC-UDP":{"connection_frequency","packet_dynamics"},"Infiltration - NMAP Portscan":{"destination_diversity"}},
              "2017_corrected":{"Portscan":{"destination_diversity"},"DDoS":{"connection_frequency","packet_dynamics"},"Infiltration - Portscan":{"destination_diversity"}}}[dataset]
    with (folder/"alerts.csv").open("w",encoding="utf-8",newline="") as stream, (folder/"controls.csv").open("w",encoding="utf-8",newline="") as control_stream, (folder/"evidence_seed42.jsonl").open("w",encoding="utf-8") as evidence:
        table=csv.writer(stream); controls=csv.writer(control_stream)
        table.writerow(("model","seed","source_file","source_row","label","is_attack","global_alert","context_alert","primary_category","all_categories","top_features"))
        controls.writerow(("model","seed","scenario","source_file","source_row","original_context_alert","modified_context_alert","expected_category_with_alert","categories"))
        for name in ("isolation_forest","autoencoder"):
            runs=[]; scenario_totals={category:Counter() for category in scenarios}; total=Counter()
            for seed in SEEDS:
                if name=="isolation_forest" and dataset=="2018_corrected":
                    focused=ROOT/"improvements/isolation_refinement_2018_corrected"
                    variant=read_json(focused/"selection.json")["chosen"]
                    bundle=joblib.load(focused/f"{variant}_{seed}.joblib")
                else:
                    variant=read_json(original/"selection.json")[name]["chosen"]
                    bundle=joblib.load(original/f"{name}_{variant}_{seed}.joblib")
                selected=[full_features.index(field) for field in bundle["features"]]
                inputs={split:matrix[:,selected] for split,matrix in full.items()}
                cal=score(bundle,inputs["calibration"],name); test=score(bundle,inputs["test"],name)
                g,c,limits,calibration=get_threshold_decisions(cal,test,keys,0.01,1000)
                alert_indices=np.flatnonzero(g|c)
                importance=contributions(bundle,inputs["test"][alert_indices],name)
                assert importance.shape==inputs["test"][alert_indices].shape and np.isfinite(importance).all()
                explanations={}
                for i,attribution in zip(alert_indices,importance,strict=True):
                    record=samples["test"][0][i]
                    item=explain_one(inputs["test"][i],attribution,bundle["features"],full_features,profiles[resolved[i]])
                    primary=next(iter(item["categories"]),"unassigned")
                    top=[entry["feature"] for entry in item["top_features"]]
                    table.writerow((name,seed,*record[:3],int(record[3]),int(g[i]),int(c[i]),primary,"|".join(item["categories"]),"|".join(top)))
                    if c[i]:
                        explanations[f"{record[0]}:{record[1]}"]={"category":primary,"top":top}
                        total["context_alerts"]+=1; total["assigned"]+=bool(item["categories"])
                        possible=expected.get(record[2]) if record[3] else None
                        if possible:
                            total["eligible_attack_alerts"]+=1
                            total["descriptively_compatible"]+=bool(possible.intersection(item["categories"]))
                    if seed==42:
                        evidence.write(json.dumps({"model":name,"seed":seed,"source_file":record[0],"source_row":record[1],"label":record[2],"is_attack":record[3],"raw_score":float(test[i]),"context_threshold":float(limits[i]),"profile_context":resolved[i],**item})+"\n")
                runs.append({"explanations":explanations})
                for category,values in scenarios.items():
                    transformed=values[:,selected]
                    scores=score(bundle,transformed,name)
                    attributions=contributions(bundle,transformed,name)
                    alerts=scores>limits[control_indices]
                    for j,index in enumerate(control_indices):
                        item=explain_one(transformed[j],attributions[j],bundle["features"],full_features,profiles[resolved[index]])
                        hit=bool(alerts[j] and category in item["categories"])
                        scenario_totals[category].update({"rows":1,"original_alerts":int(c[index]),"modified_alerts":int(alerts[j]),"new_alerts":int(alerts[j] and not c[index]),"expected_category_with_alert":int(hit)})
                        record=samples["test"][0][index]
                        controls.writerow((name,seed,category,record[0],record[1],int(c[index]),int(alerts[j]),int(hit),"|".join(item["categories"])))
            summary["models"][name]={"features":bundle["features"],"summary":dict(total),"stability":stability(runs),"controls":{key:dict(value) for key,value in scenario_totals.items()}}
            print(dataset,name,"explanation checks completed",flush=True)
    write_json(folder/"summary.json",summary)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        for dataset in ("2018_corrected","2017_corrected"):
            run(dataset)
