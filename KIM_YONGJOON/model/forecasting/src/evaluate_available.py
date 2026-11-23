from pathlib import Path
import json
import numpy as np
import pandas as pd
from paths import OUT,SOURCE

def metrics(y,p):
    e=np.asarray(p,dtype=float)-np.asarray(y,dtype=float)
    return {'n':len(e),'rmse':float(np.sqrt(np.mean(e**2))),
            'mae':float(np.mean(np.abs(e))),'median_ae':float(np.median(np.abs(e))),
            'p95_ae':float(np.quantile(np.abs(e),.95)),'bias':float(e.mean())}

def main():
    selected=json.loads((OUT/'model_selection.json').read_text())
    d=np.load(OUT/'data/test_forecast.npz',allow_pickle=False)
    pred=np.load(OUT/'predictions'/f'{selected["selected_hf_model"]}_seed{selected["seed"]}_test.npy')
    baseline=np.load(OUT/'predictions/context_mean_test.npy')
    y=d['raw_y'];valid=d['feature_mask'][:,:,0].sum(1)
    groups={'all':np.ones(len(y),bool),'motion_zero':y==0,'motion_positive':y>0,
            'observed_24_to_26':valid<=26,'observed_27_to_30':valid>=27}
    rows=[]
    for name,p in [('patchtst_selected',pred),('context_mean',baseline)]:
        for group,mask in groups.items():
            if mask.any():rows.append({'model':name,'group':group,**metrics(y[mask],p[mask])})
    pd.DataFrame(rows).to_csv(OUT/'error_analysis.csv',index=False)
    count=0;labelled=0
    for split in ['train','validation','test']:
        a=np.load(SOURCE/'results/model_input_preparation/latest'/f'{split}_arrays.npz',allow_pickle=False)
        count+=len(a['y']);labelled+=int((a['label_mask'] & np.isin(a['y'],[0,1])).sum())
    if labelled:raise ValueError('Reviewed labels now exist; define risk targets and predictions before clinical evaluation')
    clinical={'status':'not_evaluated','reason':'reviewed_risk_labels_unavailable','input_windows':count,
              'reviewed_labels':labelled,'precision':None,'recall':None,'f1':None,
              'true_positive':None,'true_negative':None,'false_positive':None,'false_negative':None,
              'threshold':None,'normal_label_imputed':False}
    (OUT/'clinical_metrics.json').write_text(json.dumps(clinical,indent=2))
    print(json.dumps({'forecast_groups':len(rows),'clinical_status':clinical['status'],'reviewed_labels':labelled}))

if __name__=='__main__':main()
