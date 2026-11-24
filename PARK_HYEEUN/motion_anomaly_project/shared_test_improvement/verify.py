"""Reapply fixed saved models/thresholds. Never searches or refits."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from model_core import feature_frame,metrics
from run import sha,EXPECTED_TEST_SHA,load_npz


def verify(dataset,result):
    dataset=Path(dataset);result=Path(result)
    assert sha(dataset/'test_evaluation.npz')==EXPECTED_TEST_SHA
    z=load_npz(dataset/'test_evaluation.npz');m=pd.read_csv(dataset/'test_metadata.csv',float_precision='round_trip')
    assert z['feature_names'][0]=='motion_index'
    assert np.array_equal(m.sample_id,z['sample_ids'])
    old=pd.read_csv(result/'test_metrics.csv');rows=[]
    for name in ['historical','baseline_calibrated','improved']:
        models=result/'models' if (result/'models').is_dir() else result.parent/'models'
        b=joblib.load(models/f'{name}.joblib')
        f=feature_frame(z['X_raw'][:,:,0],z['feature_mask'][:,:,0],m[['past60_mean','past60_std','past60_count']].to_numpy(),**b['constants'])
        scores=b['model'].score(f)
        for policy,t in b['thresholds'].items():
            for scope in ['primary','auxiliary','isolated_spike','level_shift']:
                flag=(m.evaluation_role.eq(scope) if scope in ['primary','auxiliary'] else m.paired_transformation_type.eq(scope)).to_numpy()
                rows.append(dict(model=name,policy=policy,scope=scope,**metrics(z['y_experiment'][flag],scores[flag],t)))
    fresh=pd.DataFrame(rows)
    keys=['model','policy','scope'];merged=old.merge(fresh,on=keys,suffixes=('_stored','_new'),validate='one_to_one')
    assert len(merged)==len(old)==len(fresh)
    for c in [x for x in old if x not in keys]:assert np.allclose(merged[c+'_stored'],merged[c+'_new'],rtol=1e-12,atol=1e-12),c
    print(json.dumps(dict(verified=True,rows=len(fresh),test_sha256=sha(dataset/'test_evaluation.npz'))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--results',required=True)
    a=p.parse_args();verify(a.dataset,a.results)
