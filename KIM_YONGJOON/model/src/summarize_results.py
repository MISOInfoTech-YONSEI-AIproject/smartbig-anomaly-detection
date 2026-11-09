from pathlib import Path
import json
import numpy as np
import pandas as pd
from paths import OUT,ROOT,SOURCE
def main():
    b=json.loads((OUT/'benchmark.json').read_text());c=json.loads((OUT/'chronos_benchmark.json').read_text())
    assert b['all_complete']
    rows=[]
    for name,metrics in b['baselines'].items():
        for split in ['validation','test']:rows.append({'model':name,'mode':'baseline','seed':'', 'split':split,**metrics[split]})
    for r in b['neural_runs']:
        for split in ['validation','test']:rows.append({'model':r['model'],'mode':'trained locally','seed':r['seed'],'split':split,**r['metrics'][split]})
    for split in ['validation','test']:rows.append({'model':'chronos2small','mode':'zero-shot median','seed':'','split':split,**c['metrics'][split]})
    pd.DataFrame(rows).to_csv(OUT/'comparison_metrics.csv',index=False)
    means={n:float(np.mean([r['metrics']['validation']['rmse'] for r in b['neural_runs'] if r['model']==n])) for n in ['patchtsmixer','patchtst']}
    means['chronos2small']=c['metrics']['validation']['rmse']
    hf=min(means,key=means.get)
    baseline=min(b['baselines'],key=lambda n:b['baselines'][n]['validation']['rmse'])
    selected={'selected_hf_model':hf,'validation_rmse_by_hf_model':means,
              'best_baseline_by_validation':baseline,'criterion':'mean validation RMSE across three training seeds; Chronos zero-shot deterministic median',
              'risk_model_validated':False,'clinical_labels_available':False,'risk_threshold':None}
    if hf!='chronos2small':
        runs=[r for r in b['neural_runs'] if r['model']==hf]
        best=min(runs,key=lambda r:r['metrics']['validation']['rmse'])
        selected.update(seed=best['seed'],checkpoint=best['checkpoint'])
        predname=f'{hf}_seed{best["seed"]}_test.npy'
    else:
        selected.update(checkpoint='models/chronos-2-small',seed=None)
        predname='chronos2small_test.npy'
    data=np.load(OUT/'data/test_forecast.npz');y=data['raw_y']
    p=np.load(OUT/'predictions'/predname);base=np.load(OUT/'predictions'/f'{baseline}_test.npy')
    patients=np.unique(data['patient_ids']);groups=[np.flatnonzero(data['patient_ids']==pid) for pid in patients]
    rng=np.random.default_rng(20261109);diff=[]
    for _ in range(2000):
        ix=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))])
        diff.append(np.sqrt(np.mean((y[ix]-p[ix])**2))-np.sqrt(np.mean((y[ix]-base[ix])**2)))
    interval=np.quantile(diff,[.025,.975])
    selected['test_rmse_difference_vs_baseline']=float(np.sqrt(np.mean((y-p)**2))-np.sqrt(np.mean((y-base)**2)))
    selected['test_patient_bootstrap_rmse_difference_95pct_interval']=interval.tolist()
    selected['bootstrap']={'resamples':2000,'unit':'patient','patients':len(patients),'negative_means_hf_better':True,
                            'limitation':'exploratory patient bootstrap, not clinical validation or multiple-comparison adjusted'}
    selected['baseline_improvement_demonstrated']=bool(interval[1]<0)
    selected['adoption_scope']='research prototype; retain the simple baseline, no clinical risk decision or automatic alert'
    (OUT/'model_selection.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2))
    print(json.dumps(selected,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
