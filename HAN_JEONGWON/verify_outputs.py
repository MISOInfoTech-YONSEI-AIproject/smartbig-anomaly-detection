"""Independent checks of saved tables and training transformations."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

def verify(root):
 checks={}
 s=json.loads((root/'quality/summary.json').read_text(encoding='utf-8'))
 for name in ['gateway','motion']:
  c=s['processing_counts'][name]
  checks[name+'_row_reconciliation']=(c['parsed_rows']==c['clean_rows']+
           c['invalid_key_rows']+c['equivalent_duplicates']+c['conflicting_rows'])
 p=pd.read_csv(root/'clean/patients.csv')
 d=pd.read_csv(root/'clean/patient_devices.csv')
 checks['patient_unique']=not p.patient_id.duplicated().any()
 checks['pair_unique']=not d.duplicated(['patient_id','device_id']).any()
 z=pd.read_csv(root/'features/patient_sensor_1min.csv')
 f=pd.read_csv(root/'features/patient_features_15min.csv')
 for df,cols in [(z,['event_time']),(f,['window_start','window_end','last_observed_time'])]:
  for c in cols: df[c]=pd.to_datetime(df[c],utc=True)
 checks['minute_unique']=not z.duplicated(['patient_id','event_time']).any()
 checks['window_unique']=not f.duplicated(['patient_id','window_start']).any()
 checks['timeline_keeps_all_raw_motion_keys']=len(z)==180000
 checks['no_conflicting_motion_value']=z.loc[z.motion_conflict,'movement_index'].isna().all()
 checks['no_conflicting_gateway_value']=z.loc[z.gateway_conflict,['value_1','value_2','value_3']].isna().all().all()
 checks['strict_past_window']=(f.last_observed_time<f.window_end).all()
 checks['window_coverage']=(f.motion_coverage.le(1)&f.gateway_coverage.le(1)).all()
 # Independent group-by of minute values verifies every saved movement mean/count.
 z['window_start']=z.event_time.dt.floor('15min')
 agg=z.groupby(['patient_id','window_start']).movement_index.agg(['mean','count'])
 joined=f.set_index(['patient_id','window_start']).join(agg)
 checks['all_window_movement_means']=np.allclose(joined.movement_mean,joined['mean'],equal_nan=True)
 checks['all_window_movement_counts']=np.array_equal(joined.movement_count,joined['count'])
 raw=pd.read_csv(root/'ml/motion_features_unscaled.csv')
 params=json.loads((root/'ml/preprocessor.json').read_text(encoding='utf-8'))
 cols=params['features']; fit=raw.loc[raw.split.eq('train'),cols]
 checks['fit_train_only_median']=np.allclose(fit.median()[cols],pd.Series(params['median'])[cols])
 iqr=(fit.quantile(.75)-fit.quantile(.25)).replace(0,1)
 checks['fit_train_only_iqr']=np.allclose(iqr[cols],pd.Series(params['scale'])[cols])
 sets={}; times={}
 for split in ['train','validation','test']:
  x=pd.read_csv(root/f'ml/{split}_scaled.csv')
  sets[split]=set(x.window_id)
  times[split]=(pd.to_datetime(x.window_start,utc=True).min(),pd.to_datetime(x.window_end,utc=True).max())
  checks[split+'_finite']=np.isfinite(x.select_dtypes(include='number')).all().all()
  original=raw.loc[raw.split.eq(split)].set_index('window_id').loc[x.window_id]
  for col in cols:
   expected=(original[col].fillna(params['median'][col])-params['center'][col])/params['scale'][col]
   checks[split+'_'+col+'_transform']=np.allclose(expected,x[col])
   checks[split+'_'+col+'_missing']=np.array_equal(original[col].isna().astype(int),x[col+'__missing'])
 checks['split_ids_disjoint']=not any(sets[a]&sets[b] for a,b in [('train','validation'),('train','test'),('validation','test')])
 checks['time_splits_ordered']=times['train'][1]<=times['validation'][0] and times['validation'][1]<=times['test'][0]
 # One source-specific regression: all six timestamp spellings represent the same instant.
 from preprocess import dates
 sample=pd.Series(['202606051517','2026-06-05 15:17:00','2026/06/05 15:17:00',
                   '2026.06.05 15:17','06/05/2026 15:17','2026-06-05 15:17:00 KST'])
 parsed=dates(sample,'Asia/Seoul')
 checks['mixed_timestamp_parser']=parsed.notna().all() and parsed.nunique()==1
 record={'passed':all(checks.values()),'checks':{k:bool(v) for k,v in checks.items()}}
 (root/'quality/independent_validation.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
 failed=[k for k,v in checks.items() if not v]
 print(json.dumps({'passed':record['passed'],'checks':len(checks),'failed':failed}))
 if failed: raise AssertionError(failed)

if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent)
 verify(parser.parse_args().output_dir)
