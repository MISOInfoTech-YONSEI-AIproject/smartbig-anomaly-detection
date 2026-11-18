"""Local inference. Outputs pattern flags; never a clinical risk classification."""
import argparse,json
from pathlib import Path
import numpy as np
import joblib
from modeling import load_neural,canonical,quality

def predict(model,x,mask,threshold):
    x,mask=canonical(x,mask);ok=quality(mask)
    scores=np.full(len(x),np.nan);scores[ok]=model.score(x[ok],mask[ok]) if ok.any() else []
    return [dict(status='scored' if valid else 'insufficient_data',pattern_score=float(score) if valid else None,pattern_flag=bool(score>=threshold) if valid else None,clinical_risk=None) for valid,score in zip(ok,scores)]

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--input',required=True);p.add_argument('--threshold',type=float,required=True);p.add_argument('--index',type=int,default=0);a=p.parse_args()
    obj=np.load(a.input,allow_pickle=False);x=obj['X'][a.index:a.index+1,:,0];mask=obj['feature_mask'][a.index:a.index+1,:,0]
    model=load_neural(a.model) if Path(a.model).suffix=='.pt' else joblib.load(a.model)
    print(json.dumps(predict(model,x,mask,a.threshold),ensure_ascii=False))
