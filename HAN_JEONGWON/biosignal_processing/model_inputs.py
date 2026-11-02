"""Explicit exploratory feature allowlist; no labels/legacy scores enter X."""
import json
import numpy as np
import pandas as pd

FEATURES=['raw_mean','raw_std','raw_min','raw_max','raw_range','online_mean','online_std',
 'mean_abs_delta_per_minute','mean_signed_delta_per_minute','online_residual_rms',
 'baseline_deviation_absmax','raw_zero_ratio','online_provisional_ratio','coverage']

def prepare(frame):
 if not set(FEATURES).issubset(frame):raise ValueError('Missing feature columns')
 selected=frame.loc[frame.quality_eligible & frame.split_group.isin(['train','validation','test'])].copy()
 params=[];outputs={}
 for (ch,unit),g in selected.groupby(['channel','unit_group'],sort=True):
  fit=g.loc[g.split_group.eq('train'),FEATURES]
  if fit.empty:
   params.append({'channel':ch,'unit':unit,'status':'no_eligible_train_rows'});continue
  med=fit.median();active=med.index[med.notna()].tolist();med=med[active]
  scale=(fit[active].quantile(.75)-fit[active].quantile(.25)).replace(0,1)
  key=ch+'__'+{'%':'percent','mL':'ml'}.get(unit,unit)
  result=g[['patient_id','device_id','channel','unit_group','window_start','window_end','split_group']].copy()
  for c in active:
   result[c]=(g[c].fillna(med[c])-med[c])/scale[c]
   result[c+'__missing']=g[c].isna().astype(int)
  assert np.isfinite(result.select_dtypes('number').to_numpy()).all()
  outputs[key]=result
  params.append({'channel':ch,'unit':unit,'status':'exploratory_only','train_fit_rows':len(fit),
    'features':active,'excluded_all_null':sorted(set(FEATURES)-set(active)),
    'median':med.to_dict(),'scale':scale.to_dict(),'labels_included':False,'clinical_model':False})
 return outputs,params

def save(frame,root):
 outputs,params=prepare(frame);directory=root/'model_inputs';directory.mkdir(exist_ok=True)
 for key,df in outputs.items():
  sub=directory/key;sub.mkdir(exist_ok=True)
  for split in ['train','validation','test']:
   df.loc[df.split_group.eq(split)].to_csv(sub/f'{split}.csv',index=False,encoding='utf-8-sig')
 (directory/'preprocessors.json').write_text(json.dumps(params,ensure_ascii=False,indent=2),encoding='utf-8')
 return [{'group':k,'rows':len(v),'split_counts':v.split_group.value_counts().to_dict()} for k,v in outputs.items()]
