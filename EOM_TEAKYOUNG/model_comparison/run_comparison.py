"""Fixed five-model original-only training and synthetic-pattern development benchmark."""
from pathlib import Path
import os
os.environ.setdefault("OMP_NUM_THREADS","4")
os.environ.setdefault("MKL_NUM_THREADS","4")
import argparse
import base64
import hashlib
import inspect
import json
import time
from importlib.metadata import distribution, version

import joblib
import numpy as np
import torch
from sklearn.metrics import average_precision_score

from classification_data import load_prepared_zip
from evaluation_data import read_scalers,build_split
from protocol_utils import original_view,labels,metrics,choose_threshold,write_json,write_csv,array_hash,rule_fit,rule_scores
from models import fit_classical,fit_saits,fit_usad,score_bundle,reload_bundle,make_saits

ROOT=Path(__file__).resolve().parent
SEEDS=[20261110,20261111,20261112]
SETTINGS={"lof":[20,50],"isolation_forest":[128,256],"pca":[.8,.95],"usad":[16,32],"saits":[16,32]}


def source_audit():
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.ensemble import IsolationForest
    from sklearn.decomposition import PCA
    from pypots.imputation.saits.core import _SAITS
    core=make_saits(16)
    classes=[("scikit-learn",LocalOutlierFactor),("scikit-learn",IsolationForest),
             ("scikit-learn",PCA),("pypots",_SAITS),("pypots",type(core.encoder))]
    rows=[]
    for package,cls in classes:
        path=Path(inspect.getsourcefile(cls));digest=hashlib.sha256(path.read_bytes()).digest()
        dist=distribution(package)
        entries=[f for f in dist.files if Path(dist.locate_file(f)).resolve()==path.resolve()]
        recorded=entries[0].hash.value if entries and entries[0].hash else None
        expected=base64.urlsafe_b64encode(digest).decode().rstrip("=")
        rows.append({"package":package,"version":version(package),"class":cls.__name__,
                     "relative_module":str(entries[0]) if entries else path.name,
                     "sha256":digest.hex(),"matches_installed_distribution_record":recorded==expected})
    if not all(r["matches_installed_distribution_record"] for r in rows):
        raise RuntimeError("Public library source differs from installed package RECORD")
    vendor=[]
    for name in ["usad.py","utils.py","README.md"]:
        vendor.append({"file":name,"url":f"https://github.com/manigalati/usad/blob/master/{name}",
                       "sha256":hashlib.sha256((ROOT/"vendor/usad"/name).read_bytes()).hexdigest()})
    return {"installed_source_checks":rows,"usad_source_snapshot":vendor,
            "usad_snapshot_note":"GitHub file content retrieved 2026-11-12; text normalized to LF; saved content hashes pin this run, no commit SHA claimed",
            "usad_loading":"Only original Encoder/Decoder/UsadModel AST class definitions loaded; architectures unchanged",
            "usad_adapter_changes":["Train-only min/max scaling and median filling for sigmoid network",
                                    "Original missing positions excluded from both objectives and movement scoring",
                                    "Clear all gradients before each of the two optimizer updates",
                                    "Original-only validation positive motion MSE checkpoint/early stopping"],
            "saits_adapter_changes":["Public PyPOTS architecture; external observed-only masked-MSE loop",
                                     "Hide 2/6 blocks in training; suppress linked MA3/residual/delta inputs",
                                     "Six leave-one-block-out movement reconstruction scores"],
            "local_code_sha256":{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ["models.py","classification_data.py","evaluation_data.py","protocol_utils.py"]}}


def subset(d,n):
    from dataclasses import replace
    return replace(d,X=d.X[:n],feature_mask=d.feature_mask[:n],window_ids=d.window_ids[:n],
                   metadata=d.metadata[:n],y=d.y[:n],label_mask=d.label_mask[:n])


def invariance_check(name,bundle,d):
    x=d.X[:8].copy();mask=d.feature_mask[:8]
    first=score_bundle(name,bundle,x,mask)
    for value in [1e6,np.nan]:
        corrupted=x.copy();corrupted[~mask]=value
        after=score_bundle(name,bundle,corrupted,mask)
        np.testing.assert_allclose(first,after,rtol=1e-5,atol=1e-6)
    return True


def fit_one(name,setting,seed,train,val,scalers,folder,smoke=False):
    folder.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    if name in ["lof","isolation_forest","pca"]:
        bundle=fit_classical(name,setting,seed,train.X,train.feature_mask,scalers["motion_index"])
        joblib.dump(bundle,folder/"model.joblib")
        meta={"training_seconds":time.perf_counter()-start,"parameters":None}
        history=[]
    elif name=="saits":
        bundle,history,meta=fit_saits(int(setting),seed,train,val,folder,epochs=1 if smoke else 20)
    elif name=="usad":
        bundle,history,meta=fit_usad(int(setting),seed,train,val,folder,epochs=1 if smoke else 20)
    else:raise ValueError(name)
    meta.update(model=name,setting=setting,seed=seed,fit_windows=len(train.X),injected_training_windows=0)
    write_json(folder/"fit.json",meta)
    if history:write_csv(folder/"history.csv",history)
    loaded=reload_bundle(name,folder)
    before=score_bundle(name,bundle,val.X[:16],val.feature_mask[:16])
    after=score_bundle(name,loaded,val.X[:16],val.feature_mask[:16])
    np.testing.assert_allclose(before,after,rtol=1e-5,atol=1e-6)
    invariance_check(name,loaded,val)
    return loaded,meta,{"model":name,"setting":setting,"seed":seed,"save_reload_matches":True,
                        "invalid_placeholder_invariant":True}


def paired_bootstrap(y,a,b,patients,seed=111212,iterations=1000):
    ids=np.unique(patients);groups=[np.flatnonzero(patients==p) for p in ids]
    rng=np.random.default_rng(seed);differences=[]
    for _ in range(iterations):
        ix=np.concatenate([groups[j] for j in rng.integers(0,len(ids),len(ids))])
        differences.append(average_precision_score(y[ix],a[ix])-average_precision_score(y[ix],b[ix]))
    return {"patients":len(ids),"iterations":iterations,"seed":seed,
            "ap_difference":float(average_precision_score(y,a)-average_precision_score(y,b)),
            "exploratory_95_interval":np.quantile(differences,[.025,.975]).tolist(),
            "scope":"Paired patient bootstrap of fixed-seed fitted models; reused development data and model selection uncertainty not removed"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-zip",required=True)
    parser.add_argument("--output",type=Path,default=ROOT/"results")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args();out=args.output
    out.mkdir(parents=True,exist_ok=args.resume)
    torch.set_num_threads(4)
    data,audit=load_prepared_zip(args.source_zip);scalers=read_scalers(args.source_zip)
    original_hash=array_hash(data["train"].X,data["train"].feature_mask)
    train=original_view(data["train"],scalers);val_reference=original_view(data["validation"],scalers)
    if train.label_mask.any():raise ValueError("This protocol expects unconfirmed clinical labels")
    protocol={"models":list(SETTINGS),"settings":SETTINGS,"seeds":SEEDS,"source_audit":audit,
              "versions":{p:version(p) for p in ["numpy","pandas","torch","pypots","scikit-learn","joblib","matplotlib"]},
              "train_windows":len(train.X),"validation_source_windows":len(val_reference.X),"injected_training_windows":0,
              "common_train_view_sha256":array_hash(train.X,train.feature_mask),
              "source_train_sha256":original_hash,"scalers":scalers,
              "source_features":"same prepared 30x13 arrays; source Train scaling reused",
              "derived_view":"recompute inherited motion features equally for every variant; drop unsupported first two MA and first delta positions",
              "classical_input":"motion_core6 from raw motion recovered using saved Train scaling; imputer and RobustScaler fit on original Train only",
              "saits_input":"30x13 values and masks; six hidden five-step blocks scored one at a time; linked feature masking",
              "usad_input":"30x13, flattened390; Train-only min/max and median fill; observed-only native two-objective reconstruction adaptation",
              "usad_score":"0.5 AE1 motion squared error + 0.5 chained reconstruction motion squared error, observed targets only",
              "saits_score":"Held-out observed motion MSE; no original missing target scored",
              "deep_budget":{"max_epochs":20,"patience":5,"batch_size":128,"learning_rate":.001,"cpu_threads":4},
              "checkpoint":"lowest original Validation positive motion reconstruction MSE (model-specific scoring)",
              "setting_selection":"mean Validation AP; tie mean ROC-AUC then setting string",
              "model_selection":"highest selected-setting mean Validation AP; tie ROC-AUC then model name",
              "fixed_seed_for_final_model":SEEDS[0],"deterministic_models_single_fit":["lof","pca"],
              "validation_seed":111002,"test_seed":111003,"heldout_type_seed":111004,
              "evaluation_types":["spike","level_shift","stuck"],"heldout_type":"oscillation",
              "threshold":"Validation minimax reference alert/injected miss; tie mean error then larger threshold",
              "test_policy":"lock all five settings, seed, thresholds and development winner before constructing Test; no Test-based reselection",
              "test_reuse":"source Test used in earlier exploration; secondary technical check, not a fresh independent evaluation",
              "comparison_scope":"model plus input/scoring pipeline; different objectives and representations; not architecture-only superiority",
              "clinical_risk_performance_evaluated":False,"pretrained_weights_used":False}
    if args.resume:
        previous=json.loads((out/"protocol.json").read_text(encoding="utf-8"))
        if previous!=protocol:raise ValueError("Resume protocol does not match")
    else:write_json(out/"protocol.json",protocol)
    source=source_audit();write_json(out/"public_source_audit.json",source)
    write_json(out/"clinical_metrics.json",{"status":"not_evaluated","precision":None,"recall":None,"f1":None,
                                          "false_positive_rate":None,"false_negative_rate":None,"reason":"reviewed clinical risk labels absent"})
    smoke=[]
    for name in SETTINGS:
        _,_,check=fit_one(name,SETTINGS[name][0],SEEDS[0],subset(train,64),subset(val_reference,16),scalers,out/"smoke"/name,smoke=True)
        smoke.append(check)
    write_json(out/"smoke_checks.json",smoke)
    val,records=build_split(data["validation"],scalers,111002,"validation");y=labels(val)
    type_counts={k:sum(r["type"]==k for r in records) for k in ["spike","level_shift","stuck"]}
    write_json(out/"validation_generation.json",{"source_windows":len(records),"reference":len(records),"injected":len(records),
                                                "counts":type_counts,"masks_identical":bool(np.array_equal(val.feature_mask[:len(records)],val.feature_mask[len(records):]))})
    private=out/"private_scores";private.mkdir(exist_ok=True)
    rows=[];reload_checks=[]
    for name,settings in SETTINGS.items():
        for setting in settings:
            seeds=SEEDS if name in ["isolation_forest","usad","saits"] else [SEEDS[0]]
            for seed in seeds:
                tag=f"{name}_{str(setting).replace('.','p')}_{seed}"
                folder=out/"models"/tag
                write_json(out/"run_status.json",{"stage":"fit","model":name,"setting":setting,"seed":seed})
                if args.resume and (folder/"validation.json").exists():
                    row=json.loads((folder/"validation.json").read_text(encoding="utf-8"));rows.append(row)
                    reload_checks.append(json.loads((folder/"runtime_checks.json").read_text(encoding="utf-8")))
                    continue
                bundle,meta,check=fit_one(name,setting,seed,train,val_reference,scalers,folder)
                start=time.perf_counter();score=score_bundle(name,bundle,val.X,val.feature_mask)
                scoring_seconds=time.perf_counter()-start
                threshold=choose_threshold(y,score)
                row={"model":name,"setting":setting,"seed":seed,"training_seconds":meta["training_seconds"],
                     "validation_scoring_seconds":scoring_seconds,**metrics(y,score,threshold)}
                rows.append(row);reload_checks.append(check)
                write_json(folder/"validation.json",row);write_json(folder/"runtime_checks.json",check)
                np.savez_compressed(private/(tag+"_validation.npz"),score=score)
                write_csv(out/"validation_runs.csv",rows)
                print("VALIDATION",json.dumps(row),flush=True)
                del bundle
    options=[]
    for name,settings in SETTINGS.items():
        for setting in settings:
            group=[r for r in rows if r["model"]==name and r["setting"]==setting]
            item={"model":name,"setting":setting,"runs":len(group)}
            for metric in ["average_precision","roc_auc","f1","reference_alert_rate","injected_recall","training_seconds","validation_scoring_seconds"]:
                item[metric+"_mean"]=float(np.mean([r[metric] for r in group]))
                item[metric+"_std"]=float(np.std([r[metric] for r in group]))
            options.append(item)
    choices=[]
    for name in SETTINGS:
        group=[r for r in options if r["model"]==name]
        choices.append(sorted(group,key=lambda r:(-r["average_precision_mean"],-r["roc_auc_mean"],str(r["setting"])))[0])
    choices.sort(key=lambda r:(-r["average_precision_mean"],-r["roc_auc_mean"],r["model"]))
    selected_rows=[]
    for choice in choices:
        selected_rows.append(next(r for r in rows if r["model"]==choice["model"] and r["setting"]==choice["setting"] and r["seed"]==SEEDS[0]))
    selection={"development_winner":choices[0]["model"],"seed":SEEDS[0],"choices":choices,
               "fixed_seed_rows":selected_rows,"locked_before_test_construction":True,"no_test_reselection":True}
    write_json(out/"selection.json",selection);write_csv(out/"validation_summary.csv",choices);write_csv(out/"setting_summary.csv",options)
    print("LOCKED SELECTION",json.dumps(selection),flush=True)
    test,test_records=build_split(data["test"],scalers,111003,"test")
    unseen,_=build_split(data["test"],scalers,111004,"test",heldout=True)
    test_y=labels(test);unseen_y=labels(unseen)
    test_rows=[];unseen_rows=[];type_rows=[];test_scores={};val_scores={}
    for row in selected_rows:
        name,setting,seed=row["model"],row["setting"],row["seed"]
        tag=f"{name}_{str(setting).replace('.','p')}_{seed}";folder=out/"models"/tag
        bundle=reload_bundle(name,folder)
        threshold=row["threshold"]
        score=score_bundle(name,bundle,test.X,test.feature_mask);test_scores[name]=score
        other=score_bundle(name,bundle,unseen.X,unseen.feature_mask)
        test_rows.append({"model":name,"setting":setting,"seed":seed,**metrics(test_y,score,threshold)})
        unseen_rows.append({"model":name,"setting":setting,"seed":seed,**metrics(unseen_y,other,threshold)})
        for kind in ["spike","level_shift","stuck"]:
            keep=np.array([r["injection_type"] in ["reference",kind] for r in test.metadata])
            type_rows.append({"model":name,"type":kind,**metrics(test_y[keep],score[keep],threshold)})
        invariance_check(name,bundle,test)
        val_scores[name]=np.load(private/(tag+"_validation.npz"),allow_pickle=False)["score"]
        np.savez_compressed(private/(name+"_test.npz"),score=score)
        del bundle
    write_csv(out/"test_results.csv",test_rows);write_csv(out/"unseen_oscillation_results.csv",unseen_rows);write_csv(out/"test_types.csv",type_rows)
    winner,runner=choices[0]["model"],choices[1]["model"]
    bootstrap={"winner":winner,"runner_up":runner,
               "validation":paired_bootstrap(y,val_scores[winner],val_scores[runner],np.array([r["patient_id"] for r in val.metadata])),
               "test_secondary":paired_bootstrap(test_y,test_scores[winner],test_scores[runner],np.array([r["patient_id"] for r in test.metadata]),seed=111213)}
    write_json(out/"paired_bootstrap.json",bootstrap)
    rule=rule_fit(train.X,train.feature_mask);rv=rule_scores(val,rule);rt=choose_threshold(y,rv)
    write_json(out/"rule_reference.json",{"configuration":rule,"validation":metrics(y,rv,rt),"test_secondary":metrics(test_y,rule_scores(test,rule),rt)})
    if array_hash(data["train"].X,data["train"].feature_mask)!=original_hash:raise RuntimeError("Source arrays changed")
    if hashlib.sha256(Path(args.source_zip).read_bytes()).hexdigest()!=audit["source_zip_sha256"]:raise RuntimeError("Source ZIP changed")
    write_json(out/"completion.json",{"completed":True,"model_families":5,"full_fit_count":len(rows),
                                      "all_full_fits_save_reload_passed":all(r["save_reload_matches"] for r in reload_checks),
                                      "all_full_fits_placeholder_invariance_passed":all(r["invalid_placeholder_invariant"] for r in reload_checks),
                                      "full_fit_checks":reload_checks,"source_unchanged":True,"test_not_used_for_selection":True,
                                      "risk_performance_evaluated":False})
    write_json(out/"run_status.json",{"stage":"complete","development_winner":winner})
    print("COMPLETED",winner,flush=True)


if __name__=="__main__":main()
