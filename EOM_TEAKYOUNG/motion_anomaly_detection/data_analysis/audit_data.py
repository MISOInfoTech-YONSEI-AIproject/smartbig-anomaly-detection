"""Audit input time structure using Train only for temporal/feature statistics."""
from pathlib import Path
import json,hashlib,zipfile,io
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
CSV=ROOT.parent / 'data' / 'patient_model_dataset.csv'
ZIP=CSV.parent/'smartbig-anomaly-detection-main.zip'


def main():
    cols=['row_id','patient_id','timestamp','sequence_id','split','motion_index','motion_index_mask',
          'motion_ma3','motion_ma3_mask','motion_residual_ma3','motion_residual_ma3_mask','motion_delta1','motion_delta1_mask','risk_label','label_mask']
    d=pd.read_csv(CSV,usecols=cols); d['timestamp']=pd.to_datetime(d.timestamp)
    dt=d.groupby('patient_id',sort=False).timestamp.diff().dt.total_seconds()
    s=d.sort_values(['patient_id','timestamp']); delta=s.groupby('patient_id').timestamp.diff().dt.total_seconds()
    tr=s[s.split.eq('train')].copy(); x=tr.motion_index.where(tr.motion_index_mask.eq(1))
    center=x.groupby(tr.sequence_id).transform('mean'); centered=x-center
    correlations=[]; per=[]; rng=np.random.default_rng(1112)
    for lag in [1,2,3,5,10]:
        previous=x.groupby(tr.sequence_id).shift(lag); prior_centered=centered.groupby(tr.sequence_id).shift(lag)
        ok=x.notna()&previous.notna()
        correlations.append({'lag_minutes':lag,'pairs':int(ok.sum()),'pooled_r':float(x[ok].corr(previous[ok])),
                             'within_sequence_centered_r':float(centered[ok].corr(prior_centered[ok]))})
    for _,g in tr.groupby('sequence_id'):
        a=g.motion_index.to_numpy(); m=g.motion_index_mask.eq(1).to_numpy(); ok=m[1:]&m[:-1]
        if ok.sum()<10: continue
        b=a.copy(); b[m]=rng.permutation(b[m])
        r=np.corrcoef(a[:-1][ok],a[1:][ok])[0,1]; shuffled=np.corrcoef(b[:-1][ok],b[1:][ok])[0,1]
        if np.isfinite(r) and np.isfinite(shuffled):per.append([r,shuffled])
    per=np.asarray(per)
    with zipfile.ZipFile(ZIP) as z:
        root=next(n[:-len('normalization_parameters.csv')] for n in z.namelist() if n.endswith('model_input_preparation/latest/normalization_parameters.csv'))
        params=pd.read_csv(io.BytesIO(z.read(root+'normalization_parameters.csv')))
        scale=params[params['변수'].eq('motion_index')].iloc[0]
        with np.load(io.BytesIO(z.read(root+'train_arrays.npz')),allow_pickle=False) as a:
            ids=a['row_ids'].astype(str).ravel(); mask=a['feature_mask'][:,:,0].ravel()
            reconstructed=a['X'][:,:,0].astype(float).ravel()*scale['나눗값']+scale['중심값']
            original=d.set_index('row_id').loc[ids,'motion_index'].to_numpy()
            max_error=float(np.max(np.abs(reconstructed[mask]-original[mask])))
            assert max_error<1e-6
    result={'rows':len(d),'patients':int(d.patient_id.nunique()),'raw_order_negative_steps':int(dt.lt(0).sum()),
      'duplicate_patient_timestamp_rows':int(d.duplicated(['patient_id','timestamp']).sum()),
      'sorted_intervals_seconds':{str(k):int(v) for k,v in delta.value_counts().items()},
      'train_motion_summary':x.describe().to_dict(),'train_lag_correlations':correlations,
      'sequence_lag1_median':float(np.median(per[:,0])),'shuffled_sequence_lag1_median':float(np.median(per[:,1])),
      'train_sequences_checked':len(per),'csv_train_array_motion_max_error':max_error,
      'csv_sha256':hashlib.sha256(CSV.read_bytes()).hexdigest(),
      'risk_label_counts':{str(k):int(v) for k,v in d.risk_label.value_counts().items()},
      'clinical_label_mask_sum':int(d.label_mask.sum()),
      'scope':'linear autocorrelation and a single descriptive permutation; not a proof of temporal independence'}
    (ROOT/'data_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures=ROOT/'figures'; figures.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].plot([r['lag_minutes'] for r in correlations],[r['pooled_r'] for r in correlations],marker='o',label='Pooled')
    axes[0].plot([r['lag_minutes'] for r in correlations],[r['within_sequence_centered_r'] for r in correlations],marker='o',label='Centered per sequence')
    axes[0].axhline(0,color='gray',lw=.7); axes[0].set_xlabel('Lag (minutes)');axes[0].set_ylabel('Correlation');axes[0].legend()
    axes[1].hist(per[:,0],bins=35,alpha=.6,label='Original order');axes[1].hist(per[:,1],bins=35,alpha=.6,label='One shuffled order')
    axes[1].set_xlabel('Within-sequence lag-1 correlation');axes[1].set_ylabel('Train sequences');axes[1].legend()
    fig.suptitle('Train only | temporal linear dependence and between-sequence effects');fig.tight_layout();fig.savefig(figures/'temporal_structure.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(9,6))
    for ax,col in zip(axes.ravel(),['motion_index','motion_ma3','motion_residual_ma3','motion_delta1']):
        valid=tr[col+'_mask'].eq(1); ax.hist(tr.loc[valid,col],bins=45);ax.set_title(col);ax.set_ylabel('Observed Train rows')
    fig.suptitle('Train variable distributions | invalid observations excluded');fig.tight_layout();fig.savefig(figures/'feature_distributions.png',dpi=170);plt.close(fig)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
