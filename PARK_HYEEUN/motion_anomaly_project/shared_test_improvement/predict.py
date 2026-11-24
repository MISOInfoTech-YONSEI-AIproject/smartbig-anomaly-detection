"""Local SmartBIG integration adapter; does not connect to SmartBIG or emit clinical risk."""
import argparse,json
from pathlib import Path
import joblib
import numpy as np
from model_core import feature_frame,gate,longest_invalid


def predict(bundle,payload,policy='alarm_05'):
    if policy not in bundle['thresholds']:raise ValueError('Unknown threshold policy')
    values=payload['motion'];mask=payload['mask']
    if len(values)!=30 or len(mask)!=30:raise ValueError('Exactly 30 one-minute time points required')
    if any(not isinstance(v,bool) for v in mask):raise ValueError('Masks must be JSON true/false')
    x=np.asarray(values,dtype=float);m=np.asarray(mask,dtype=bool)
    if x.shape!=(30,) or m.shape!=(30,):raise ValueError('Expected one-dimensional motion/mask')
    if not np.isfinite(x[m]).all() or ((x[m]<0)|(x[m]>1)).any():raise ValueError('Observed motion must be finite in [0,1]')
    # Explicit timestamps, when supplied, must be consecutive and timezone-aware.
    if 'timestamps' in payload:
        import pandas as pd
        ts=[pd.Timestamp(t) for t in payload['timestamps']]
        if len(ts)!=30 or any(t.tzinfo is None for t in ts):raise ValueError('30 timezone-aware timestamps required')
        t=pd.DatetimeIndex(pd.to_datetime(ts,utc=True))
        if not np.all(np.diff(t.asi8)==60*10**9):raise ValueError('Time points must be exactly one minute apart')
    result=dict(status='insufficient_data',anomaly_score=None,review_required=None,
        observed_count=int(m.sum()),longest_missing_run=longest_invalid(m),policy=policy,
        threshold=float(bundle['thresholds'][policy]),clinical_risk='not_evaluated',operating_policy_confirmed=False)
    if not gate(x,m):return result
    h=payload.get('past60',{});count=h.get('count',0)
    if not isinstance(count,(int,float)) or not 0<=count<=60:raise ValueError('past60.count must be in [0,60]')
    mean=h.get('mean',np.nan);std=h.get('std',np.nan)
    if count>=24 and (mean is None or std is None or not np.isfinite([mean,std]).all() or std<0):raise ValueError('Valid past60 mean/std required when count>=24')
    hist=np.array([[np.nan if mean is None else mean,np.nan if std is None else std,count]],float)
    f=feature_frame(x[None,:],m[None,:],hist,**bundle['constants']);score=float(bundle['model'].score(f)[0])
    result.update(status='scored',anomaly_score=score,review_required=score>=result['threshold'],
        context_available=bool(count>=24 and np.isfinite(hist[0,:2]).all()))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--input',required=True);p.add_argument('--policy',default='alarm_05')
    a=p.parse_args();print(json.dumps(predict(joblib.load(a.model),json.loads(Path(a.input).read_text()),a.policy),ensure_ascii=False,indent=2,allow_nan=False))
