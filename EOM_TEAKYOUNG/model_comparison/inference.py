"""Run one saved detector; pattern flags are not clinical risk judgments."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from classification_data import load_prepared_zip
from protocol_utils import original_view
from models import score_bundle,reload_bundle


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-zip",required=True)
    parser.add_argument("--results",type=Path,default=Path(__file__).resolve().parent/"results")
    parser.add_argument("--model",choices=["lof","isolation_forest","pca","usad","saits"])
    parser.add_argument("--split",choices=["train","validation","test"],default="test")
    parser.add_argument("--window-index",type=int,default=0)
    args=parser.parse_args();torch.set_num_threads(4)
    protocol=json.loads((args.results/"protocol.json").read_text(encoding="utf-8"))
    selection=json.loads((args.results/"selection.json").read_text(encoding="utf-8"))
    name=args.model or selection["development_winner"]
    row=next(r for r in selection["fixed_seed_rows"] if r["model"]==name)
    data,audit=load_prepared_zip(args.source_zip)
    if audit["source_zip_sha256"]!=protocol["source_audit"]["source_zip_sha256"]:
        raise ValueError("Input source version differs from training source")
    scalers={k:tuple(v) for k,v in protocol["scalers"].items()}
    d=original_view(data[args.split],scalers)
    ix=args.window_index
    if ix<0 or ix>=len(d.X):raise ValueError("Window index outside the selected split")
    tag=f"{name}_{str(row['setting']).replace('.','p')}_{row['seed']}"
    bundle=reload_bundle(name,args.results/"models"/tag)
    score=float(score_bundle(name,bundle,d.X[ix:ix+1],d.feature_mask[ix:ix+1])[0])
    if not np.isfinite(score):raise RuntimeError("Nonfinite anomaly score")
    print(json.dumps({"model":name,"status":"scored","split":args.split,"window_index":ix,
                      "score":score,"threshold":row["threshold"],"pattern_flag":score>=row["threshold"],
                      "clinical_risk":None,"threshold_basis":"synthetic-pattern Validation; not a clinical cutoff"},ensure_ascii=False,indent=2))


if __name__=="__main__":main()
