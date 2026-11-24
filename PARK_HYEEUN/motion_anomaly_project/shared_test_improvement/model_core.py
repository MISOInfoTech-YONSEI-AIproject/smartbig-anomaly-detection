"""Leakage-aware masked 30-minute LOF detector. Never uses experimental labels as features."""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support, confusion_matrix

PARENT = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(PARENT))
from motion_experiment import extract

EVENT14=['motion_mean','motion_std','motion_max','motion_iqr','motion_q90','zero_fraction',
         'delta_abs_mean','delta_abs_max','local_deviation_max','half_median_change',
         'max_split_mean_change','curvature_abs_mean','top3_mean','half_std_change']
RELATIVE=['relative_mean','relative_max','relative_q90','relative_std']


def longest_invalid(mask):
    longest=run=0
    for x in mask:
        run=0 if x else run+1;longest=max(longest,run)
    return longest


def gate(x,mask):
    valid=np.asarray(mask,bool)&np.isfinite(x)
    return valid.sum()>=24 and longest_invalid(valid)<=2


def feature_frame(x,mask,history,low,high,center,scale):
    out=[]
    for raw,m,past in zip(x,mask,history):
        v=np.array(raw,dtype=float,copy=True);m=np.asarray(m,bool)
        v[~m|~np.isfinite(v)]=np.nan
        p=pd.DataFrame({'motion_index':v,'motion_index_mask':np.isfinite(v).astype(int)})
        f=extract(p,low,high)
        d=np.diff(v);a=np.abs(d[np.isfinite(d)])
        cur=np.diff(v,n=2);cur=cur[np.isfinite(cur)]
        local=np.abs(v[1:-1]-(v[:-2]+v[2:])/2);local=local[np.isfinite(local)]
        observed=v[np.isfinite(v)]
        f['delta_abs_mean']=a.mean() if len(a) else np.nan
        f['delta_abs_max']=a.max() if len(a) else np.nan
        f['local_deviation_max']=local.max() if len(local) else np.nan
        f['curvature_abs_mean']=np.abs(cur).mean() if len(cur) else np.nan
        f['top3_mean']=np.sort(observed)[-3:].mean() if len(observed)>=3 else np.nan
        f['half_median_change']=abs(np.nanmedian(v[:15])-np.nanmedian(v[15:])) if np.isfinite(v[:15]).sum()>=8 and np.isfinite(v[15:]).sum()>=8 else np.nan
        f['half_std_change']=abs(np.nanstd(v[:15])-np.nanstd(v[15:])) if np.isfinite(v[:15]).sum()>=8 and np.isfinite(v[15:]).sum()>=8 else np.nan
        changes=[]
        for cut in range(8,23):
            left,right=v[:cut],v[cut:]
            if np.isfinite(left).sum()>=6 and np.isfinite(right).sum()>=6:
                changes.append(abs(np.nanmean(left)-np.nanmean(right)))
        f['max_split_mean_change']=max(changes) if changes else np.nan
        ready=past[2]>=24 and np.isfinite(past[:2]).all()
        c=past[0] if ready else center;s=max(past[1],scale*.25) if ready else scale
        for name,source in zip(RELATIVE[:3],['motion_mean','motion_max','motion_q90']):f[name]=(f[source]-c)/s
        f['relative_std']=f['motion_std']/s
        out.append(f)
    return pd.DataFrame(out)


class Detector:
    def __init__(self,config,names):self.config=config.copy();self.names=list(names)
    def fit(self,features,extra=None):
        # Imputer and scaler always fitted on original Train, even for augmentation.
        original=features[self.names]
        self.imputer=SimpleImputer(strategy='median').fit(original)
        self.scaler=(StandardScaler() if self.config['scaler']=='standard' else RobustScaler()).fit(self.imputer.transform(original))
        raw=original if extra is None else pd.concat([original,extra[self.names]],ignore_index=True)
        self.model=LocalOutlierFactor(n_neighbors=self.config['neighbors'],metric=self.config['metric'],novelty=True,n_jobs=1)
        self.model.fit(self.scaler.transform(self.imputer.transform(raw)))
        return self
    def score(self,features):
        score=-self.model.score_samples(self.scaler.transform(self.imputer.transform(features[self.names])))
        if not np.isfinite(score).all():raise ValueError('Non-finite model scores')
        return score


def thresholds(y,s):
    original=np.sort(np.asarray(s)[np.asarray(y)==0])[::-1]
    result={}
    for b in [.01,.05,.10,.20]:
        k=int(np.floor(len(original)*b))
        # Conservative ties: <= floor(n*budget) original alarms with score >= threshold.
        result[f'alarm_{int(b*100):02d}']=float(np.nextafter(original[k],np.inf))
    vals=np.unique(s)
    candidates=np.r_[np.nextafter(vals[-1],np.inf),vals]
    def cost(t):
        pred=s>=t;fpr=pred[y==0].mean();fnr=(~pred[y==1]).mean()
        return (max(fpr,fnr),fpr+fnr,-t)
    result['balanced']=float(min(candidates,key=cost))
    return result


def metrics(y,s,t):
    pred=np.asarray(s)>=t;y=np.asarray(y)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    p,r,f,_=precision_recall_fscore_support(y,pred,average='binary',zero_division=0)
    return dict(n=len(y),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),precision=float(p),recall=float(r),f1=float(f),
        ap=float(average_precision_score(y,s)),auroc=float(roc_auc_score(y,s)),
        original_alarm_fraction=float(fp/(tn+fp)),threshold=float(t))


def macro_ap(meta,s):
    aps=[]
    for typ in ['isolated_spike','level_shift']:
        flag=meta.paired_transformation_type.eq(typ).to_numpy()
        if not flag.any():raise ValueError(f'Missing primary type: {typ}')
        aps.append(average_precision_score(meta.experiment_label.to_numpy()[flag],np.asarray(s)[flag]))
    return float(np.mean(aps))


def bootstrap_differences(meta,score_a,score_b,threshold_a,threshold_b,repeats=2000,seed=20261124):
    rng=np.random.default_rng(seed);groups=meta.split_group_id.unique()
    indices=[np.flatnonzero(meta.split_group_id.eq(g).to_numpy()) for g in groups]
    result=[]
    y=meta.experiment_label.to_numpy()
    for _ in range(repeats):
        idx=np.concatenate([indices[i] for i in rng.integers(0,len(indices),len(indices))])
        ya=y[idx];a=score_a[idx];b=score_b[idx]
        if len(np.unique(ya))<2:continue
        pa=a>=threshold_a;pb=b>=threshold_b
        def f1(p):
            tp=(p&(ya==1)).sum();return 2*tp/max(1,p.sum()+(ya==1).sum())
        result.append([average_precision_score(ya,b)-average_precision_score(ya,a),f1(pb)-f1(pa),pb[ya==1].mean()-pa[ya==1].mean()])
    a=np.asarray(result);out={}
    for i,name in enumerate(['ap_difference','f1_difference','recall_difference']):
        out[name]={'lower':float(np.quantile(a[:,i],.025)),'upper':float(np.quantile(a[:,i],.975))}
    return dict(groups=len(groups),repeats=len(a),seed=seed,interval='paired group bootstrap percentile 95%; conditional on fixed models and thresholds',metrics=out)
