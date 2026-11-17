"""Validation-only controlled perturbation sensitivity; NOT clinical accuracy."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from motion_experiment import prepare, extract, valid_signal, fit_score, MODELS


def evaluate(data, baseline, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    _, windows, table, thresholds = prepare(data)
    config = json.loads((Path(baseline)/'experiment_config.json').read_text())
    all_features = config['selected_features']
    # Pure motion features avoid inconsistent synthetic immobility/posture/derived states.
    motion_features = [c for c in all_features if not c.startswith(('motion_residual_ma3_', 'immobility_'))]
    basic = [c for c in motion_features if c in ['motion_mean','motion_std','motion_min','motion_max','motion_median','motion_range']]
    validation_indices = np.flatnonzero(table.split.eq('validation').to_numpy())
    changed = []
    scenarios = ['spike', 'sustained_increase', 'late_suppression', 'rising_trend']
    for scenario in scenarios:
        rows = []
        for idx in validation_indices:
            part = windows[idx].copy()
            x = valid_signal(part, 'motion_index')
            if scenario == 'spike':
                x[14:17] = np.clip(x[14:17]+.35,0,1)
            elif scenario == 'sustained_increase':
                x = np.clip(x+.2,0,1)
            elif scenario == 'late_suppression':
                x[20:] = x[20:]*.15
            else:
                x = np.clip(x+np.linspace(0,.3,30),0,1)
            part['motion_index'] = x
            rows.append(extract(part,thresholds['low_q25'],thresholds['high_q90']))
        changed.append(pd.DataFrame(rows))
    records = []
    val = table.loc[table.split.eq('validation')].reset_index(drop=True)
    for set_name, features in [('basic_motion',basic),('expanded_motion',motion_features)]:
        train = table.loc[table.split.eq('train'),features]
        imputer = SimpleImputer(strategy='median'); scaler = StandardScaler()
        xtrain = scaler.fit_transform(imputer.fit_transform(train))
        # Score unmodified candidates and all perturbations in a single model fit.
        targets = pd.concat([val[features]]+[c[features] for c in changed],ignore_index=True)
        target = scaler.transform(imputer.transform(targets))
        for model in MODELS:
            scores, fit_time, _ = fit_score(model,xtrain,target,42)
            n = len(val); original = scores[:n]
            threshold = np.quantile(original,.95)
            for i, scenario in enumerate(scenarios):
                injected = scores[(i+1)*n:(i+2)*n]
                y = np.r_[np.zeros(n),np.ones(n)]
                combined = np.r_[original,injected]
                records.append(dict(feature_set=set_name,feature_count=len(features),model=model,
                    scenario=scenario,original_count=n,perturbed_count=n,
                    perturbation_auc=roc_auc_score(y,combined),
                    perturbation_average_precision=average_precision_score(y,combined),
                    detection_at_original_q95=float(np.mean(injected>threshold)),
                    paired_score_increase=float(np.mean(injected>original)),fit_seconds=fit_time))
    detail = pd.DataFrame(records)
    detail.to_csv(out/'perturbation_detail.csv',index=False)
    summary = detail.groupby(['feature_set','model'],sort=False).agg(
        mean_perturbation_auc=('perturbation_auc','mean'),
        mean_detection_at_original_q95=('detection_at_original_q95','mean'),
        mean_paired_score_increase=('paired_score_increase','mean'),
        feature_count=('feature_count','first'),fit_seconds=('fit_seconds','first')).reset_index()
    summary.to_csv(out/'perturbation_summary.csv',index=False)
    fig,ax = plt.subplots(figsize=(10,5))
    pivot = summary.pivot(index='model',columns='feature_set',values='mean_perturbation_auc').reindex(MODELS)
    pivot.plot.bar(ax=ax); ax.set(ylim=(0,1),ylabel='Mean controlled-perturbation AUROC',xlabel='',title='Validation sensitivity: artificial changes, not clinical labels')
    ax.axhline(.5,color='gray',linestyle='--'); fig.tight_layout(); fig.savefig(out/'feature_ablation.png',dpi=150); plt.close(fig)
    for metric,filename in [('perturbation_auc','perturbation_heatmap.png'),('detection_at_original_q95','detection_heatmap.png')]:
        pivot = detail[detail.feature_set.eq('expanded_motion')].pivot(index='model',columns='scenario',values=metric).reindex(MODELS)
        fig,ax = plt.subplots(figsize=(10,5)); im=ax.imshow(pivot.to_numpy(),vmin=0,vmax=1)
        ax.set_xticks(range(len(pivot.columns)),pivot.columns,rotation=25,ha='right'); ax.set_yticks(range(5),MODELS)
        for i in range(5):
            for j in range(len(pivot.columns)): ax.text(j,i,f'{pivot.iloc[i,j]:.3f}',ha='center',va='center',color='white' if pivot.iloc[i,j]<.55 else 'black')
        fig.colorbar(im,ax=ax); ax.set_title('Controlled perturbations only: '+metric)
        fig.tight_layout();fig.savefig(out/filename,dpi=150);plt.close(fig)
    (out/'stress_config.json').write_text(json.dumps(dict(seed=42,evaluation_split='validation',
        low=thresholds['low_q25'],high=thresholds['high_q90'],
        feature_sets={'basic_motion':basic,'expanded_motion':motion_features},
        scenarios={'spike':'add 0.35 to indices 14:17','sustained_increase':'add 0.2 to all values',
                   'late_suppression':'multiply indices 20:30 by 0.15','rising_trend':'add linear ramp 0 to 0.3'},
        clipping=[0,1],masks_preserved=True,labels='artificial perturbation indicator only',
        caveat='Unmodified validation may already contain anomalies; these are sensitivity metrics, not risk detection performance.'),indent=2),encoding='utf-8')
    print(summary.to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--baseline',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();evaluate(a.data,a.baseline,a.out)
