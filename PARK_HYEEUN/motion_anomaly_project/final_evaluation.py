"""Freeze Validation selection and check held-out Test once."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from motion_experiment import prepare, extract, valid_signal, fit_score


def finalize(data, stress, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    summary=pd.read_csv(Path(stress)/'perturbation_summary.csv')
    winner=summary.sort_values('mean_perturbation_auc',ascending=False,kind='stable').iloc[0]
    stress_cfg=json.loads((Path(stress)/'stress_config.json').read_text())
    features=stress_cfg['feature_sets'][winner.feature_set]
    frozen=dict(model=winner.model,feature_set=winner.feature_set,features=features,seed=42,
        selection_metric='Validation mean AUROC for four controlled perturbations',
        validation_metric=float(winner.mean_perturbation_auc),
        caveat='Perturbation discrimination is NOT clinical risk detection accuracy.')
    # Record choice before reading any Test score.
    (out/'selected_model.json').write_text(json.dumps(frozen,indent=2),encoding='utf-8')
    _,windows,table,thresholds=prepare(data)
    fit=table.loc[table.split.eq('train'),features]
    imp=SimpleImputer(strategy='median');scale=StandardScaler()
    train=scale.fit_transform(imp.fit_transform(fit))
    val=table.loc[table.split.eq('validation')].reset_index(drop=True)
    test=table.loc[table.split.eq('test')].reset_index(drop=True)
    test_indices=np.flatnonzero(table.split.eq('test').to_numpy())
    scenarios=['spike','sustained_increase','late_suppression','rising_trend']
    synthetic=[]
    for name in scenarios:
        rows=[]
        for idx in test_indices:
            p=windows[idx].copy();x=valid_signal(p,'motion_index')
            if name=='spike':x[14:17]=np.clip(x[14:17]+.35,0,1)
            elif name=='sustained_increase':x=np.clip(x+.2,0,1)
            elif name=='late_suppression':x[20:]*=.15
            else:x=np.clip(x+np.linspace(0,.3,30),0,1)
            p['motion_index']=x;rows.append(extract(p,thresholds['low_q25'],thresholds['high_q90']))
        synthetic.append(pd.DataFrame(rows)[features])
    targets=pd.concat([val[features],test[features]]+synthetic,ignore_index=True)
    scores,fit_seconds,score_seconds=fit_score(winner.model,train,scale.transform(imp.transform(targets)),42)
    nval,ntest=len(val),len(test)
    val_scores,test_scores=scores[:nval],scores[nval:nval+ntest]
    cutoff=float(np.quantile(val_scores,.95))
    selected=test_scores>cutoff
    audit=[]
    for split,frame,s in [('validation',val,val_scores),('test',test,test_scores)]:
        flag=s>cutoff
        # Share pseudonymous window IDs, not patient IDs or timestamps.
        pd.DataFrame({'window_id':frame.window_id,'score':s,'above_validation_q95':flag}).to_csv(out/f'{split}_selected_scores.csv',index=False)
        audit.append(dict(split=split,window_count=len(frame),threshold=cutoff,flagged_count=int(flag.sum()),
            flagged_fraction=float(flag.mean()),
            all_motion_valid_fraction=float(frame.quality_motion_valid_fraction.mean()),
            flagged_motion_valid_fraction=float(frame.loc[flag,'quality_motion_valid_fraction'].mean()),
            all_conflict_fraction=float(frame.quality_motion_conflict_fraction.mean()),
            flagged_conflict_fraction=float(frame.loc[flag,'quality_motion_conflict_fraction'].mean())))
    pd.DataFrame(audit).to_csv(out/'selected_quality_audit.csv',index=False)
    rows=[]
    for i,name in enumerate(scenarios):
        changed=scores[nval+(i+1)*ntest:nval+(i+2)*ntest]
        combined=np.r_[test_scores,changed];y=np.r_[np.zeros(ntest),np.ones(ntest)]
        rows.append(dict(scenario=name,perturbation_auc=roc_auc_score(y,combined),
            perturbation_average_precision=average_precision_score(y,combined),
            detection_at_validation_q95=float(np.mean(changed>cutoff)),
            paired_score_increase=float(np.mean(changed>test_scores))))
    results=pd.DataFrame(rows);results.to_csv(out/'test_perturbation_metrics.csv',index=False)
    report=dict(model=winner.model,feature_set=winner.feature_set,feature_count=len(features),
        threshold=cutoff,threshold_source='unmodified Validation q95',
        test_windows=ntest,flagged_test_windows=int(selected.sum()),
        test_mean_perturbation_auc=float(results.perturbation_auc.mean()),
        fit_seconds=fit_seconds,score_seconds=score_seconds,
        dataset_sha256=hashlib.sha256(Path(data).read_bytes()).hexdigest(),
        source_git_blob='e5516ba4a8395ec79a79c983cca62f8fc88b51ce (source ZIP)',
        labels='No clinical labels available')
    (out/'final_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(8,4));ax.hist(val_scores,bins=35,alpha=.6,label='Validation',density=True);ax.hist(test_scores,bins=35,alpha=.6,label='Test',density=True)
    ax.axvline(cutoff,color='red',linestyle='--',label='Validation q95');ax.set(xlabel='LOF anomaly score',ylabel='Density',title='Frozen selected model: held-out score distribution');ax.legend();fig.tight_layout();fig.savefig(out/'selected_score_distribution.png',dpi=150);plt.close(fig)
    chosen=list(np.argsort(-test_scores,kind='stable')[:3])+[int(np.argsort(test_scores)[ntest//2])]
    fig,axes=plt.subplots(4,1,figsize=(10,10))
    for ax,idx in zip(axes,chosen):
        p=windows[test_indices[idx]];ax.plot(range(30),valid_signal(p,'motion_index'),marker='.')
        ax.set(title=f'{test.window_id.iloc[idx]} | score={test_scores[idx]:.4f}',xlabel='Minute index',ylabel='Motion index',ylim=(-.05,1.05))
    fig.tight_layout();fig.savefig(out/'selected_test_waveforms.png',dpi=150);plt.close(fig)
    print(json.dumps(report,indent=2));print(results.to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--stress',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();finalize(a.data,a.stress,a.out)
