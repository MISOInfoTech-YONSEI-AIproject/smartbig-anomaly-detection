"""Recalculate saved-score metrics and summarize coverage without selecting models."""
from pathlib import Path
import argparse
import contextlib
import io
import json
import sys
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from classification_data import load_prepared_zip
from evaluation_data import read_scalers,build_split
from protocol_utils import metrics,write_json,write_csv

ROOT=Path(__file__).resolve().parent


def verify_row(row,score,n):
    y=np.r_[np.zeros(n,dtype=int),np.ones(n,dtype=int)]
    if len(score)!=len(y) or not np.isfinite(score).all():raise ValueError("Invalid saved score vector")
    p=score>=row['threshold'];tn=int((~p[:n]).sum());fp=int(p[:n].sum());tp=int(p[n:].sum());fn=int((~p[n:]).sum())
    expected={'tn':tn,'fp':fp,'fn':fn,'tp':tp,'n':2*n,'reference':n,'injected':n,
              'average_precision':float(average_precision_score(y,score)),
              'roc_auc':float(roc_auc_score(y,score)),
              'f1':2*tp/(2*tp+fp+fn),'precision':tp/max(tp+fp,1),
              'injected_recall':tp/n,'reference_alert_rate':fp/n,'injected_miss_rate':fn/n}
    for key,value in expected.items():
        if not np.isclose(float(row[key]),value,atol=1e-10,rtol=1e-10):raise AssertionError((row['model'],key,row[key],value))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-zip',required=True)
    p.add_argument('--results',type=Path,default=ROOT/'results');args=p.parse_args();r=args.results
    data,audit=load_prepared_zip(args.source_zip);scalers=read_scalers(args.source_zip)
    protocol=json.loads((r/'protocol.json').read_text(encoding='utf-8'))
    selected=json.loads((r/'selection.json').read_text(encoding='utf-8'))
    sources=json.loads((r/'public_source_audit.json').read_text(encoding='utf-8'))
    assert audit['source_zip_sha256']==protocol['source_audit']['source_zip_sha256']
    for name,digest in sources['local_code_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    rows=pd.read_csv(r/'validation_runs.csv',float_precision='round_trip').to_dict('records')
    for row in rows:
        tag=f"{row['model']}_{str(row['setting']).replace('.','p')}_{row['seed']}"
        # Mixed numeric CSV settings may load integral settings as floats.
        if row['model']!='pca':tag=f"{row['model']}_{int(row['setting'])}_{row['seed']}"
        score=np.load(r/'private_scores'/(tag+'_validation.npz'),allow_pickle=False)['score']
        verify_row(row,score,865)
    test_rows=pd.read_csv(r/'test_results.csv',float_precision='round_trip').to_dict('records')
    for row in test_rows:
        score=np.load(r/'private_scores'/(row['model']+'_test.npz'),allow_pickle=False)['score']
        verify_row(row,score,877)
    groups=[];associations=[];cli=[]
    for split,seed,n in [('validation',111002,865),('test',111003,877)]:
        d,_=build_split(data[split],scalers,seed,split)
        observed=data[split].feature_mask[:,:,0].sum(axis=1)
        labels=np.r_[np.zeros(n,dtype=int),np.ones(n,dtype=int)]
        for row in selected['fixed_seed_rows']:
            name=row['model']
            tag=f"{name}_{str(row['setting']).replace('.','p')}_{row['seed']}"
            path=r/'private_scores'/((tag+'_validation.npz') if split=='validation' else (name+'_test.npz'))
            score=np.load(path,allow_pickle=False)['score']
            for label,condition in [('24_to_26',observed<=26),('27_to_28',(observed>=27)&(observed<=28)),('29_to_30',observed>=29)]:
                keep=np.r_[condition,condition]
                groups.append({'model':name,'split':split,'observed_motion_group':label,
                               **metrics(labels[keep],score[keep],row['threshold'])})
            associations.append({'model':name,'split':split,'reference_windows':n,
                                 'reference_score_vs_motion_count_spearman':float(pd.Series(score[:n]).rank().corr(pd.Series(observed).rank()))})
    import inference
    previous=sys.argv.copy()
    for name in protocol['models']:
        sys.argv=['inference.py','--source-zip',args.source_zip,'--results',str(r),'--model',name,'--window-index','0']
        text=io.StringIO()
        with contextlib.redirect_stdout(text):inference.main()
        result=json.loads(text.getvalue())
        assert result['status']=='scored' and result['clinical_risk'] is None and np.isfinite(result['score'])
        cli.append({'model':name,'status':result['status'],'finite_score':True,'clinical_risk_is_null':True})
    sys.argv=previous
    write_csv(r/'coverage_error_groups.csv',groups);write_csv(r/'coverage_score_associations.csv',associations)
    write_json(r/'final_verification.json',{'validation_score_vectors_recomputed':len(rows),'test_score_vectors_recomputed':len(test_rows),
                                          'metric_recomputations_match':True,'source_and_training_code_hashes_match':True,
                                          'all_five_inference_cli_passed':True,'cli_checks':cli,
                                          'coverage_analysis':'Post-selection descriptive analysis only; no threshold or model changes'})
    print(json.dumps({'validation_vectors':len(rows),'test_vectors':len(test_rows),'cli_models':len(cli),'passed':True}))


if __name__=='__main__':main()
