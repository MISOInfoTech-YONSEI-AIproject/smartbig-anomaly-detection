"""Reproducible local preprocessing. Never overwrites the supplied raw files.
Usage: python preprocess.py --input-dir PATH --output-dir PATH
"""
from __future__ import annotations
import argparse, csv, hashlib, json, platform, re
from pathlib import Path
import numpy as np
import pandas as pd

FILES = {
 'equipment': 'raw_equipment_log_2026q2.csv',
 'gateway': 'raw_gateway_log_20260601_20260613.csv',
 'motion': 'raw_motion_20260613.csv',
 'master': 'raw_patient_device_list_20260613.xlsx',
 'legacy': 'raw_legacy_risk_assessment.xlsx',
}
MISSING = {'', 'NULL', 'N/A', '#N/A', '-', '..', '미상', 'NAN', 'NONE'}
FORMATS = ['%Y%m%d%H%M', '%Y-%m-%d %H:%M:%S', '%Y/%m/%d %H:%M:%S',
 '%Y.%m.%d %H:%M', '%m/%d/%Y %H:%M', '%Y-%m-%d', '%m/%d/%y',
 '%Y/%m/%d', '%Y.%m.%d']
POSTURE = {'SUPINE':'supine','앙와위':'supine','PRONE':'prone','복와위':'prone',
 'LEFT_LATERAL':'left_lateral','좌측위':'left_lateral','RIGHT_LATERAL':'right_lateral',
 '우측위':'right_lateral','SITTING':'sitting','좌위':'sitting',
 'OUT_OF_BED':'out_of_bed','이탈':'out_of_bed'}
CATEGORIES = {'배설':'excretion','욕창':'pressure_injury','낙상/이탈':'fall_or_exit',
 '호흡':'respiration','수면':'sleep'}

def clean(s):
 s = s.astype('string').str.strip()
 return s.mask(s.str.upper().isin(MISSING))

def dates(s, tz):
 s = clean(s).str.replace(r'\s+KST$', '', regex=True)
 result = pd.Series(pd.NaT, index=s.index, dtype='datetime64[ns]')
 for fmt in FORMATS:
  mask = result.isna() & s.notna()
  if mask.any(): result.loc[mask] = pd.to_datetime(s.loc[mask], format=fmt, errors='coerce')
 return result.dt.tz_localize(tz, ambiguous='NaT', nonexistent='NaT')

def num(s):
 return pd.to_numeric(clean(s), errors='coerce').astype(float).replace([np.inf,-np.inf],np.nan)

def boolean(s):
 mapping = {'Y':1,'N':0,'TRUE':1,'FALSE':0,'1':1,'0':0,'O':1,'X':0,
            '재실':1,'부재':0,'양성':1,'음성':0}
 return clean(s).str.upper().map(mapping).astype('Int64')

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

class Pipeline:
 def __init__(self, source, out, cfg):
  self.source, self.out, self.cfg = source, out, cfg
  self.tz = cfg['timezone']
  self.audit, self.stats, self.tables, self.timelines = [], {}, {}, {}
  self.snapshot_end = pd.Timestamp(cfg['snapshot_date'],tz=self.tz) + pd.Timedelta(days=1)
  for sub in ['clean','features','ml','quality']: (out/sub).mkdir(parents=True,exist_ok=True)

 def note(self, table, row, reason, raw='', retained=False):
  self.audit.append({'table':table,'source_row':int(row),'reason':reason,
                     'retained':retained,'raw_record':str(raw)})

 def read_csv(self, kind, columns, delimiter, header=True):
  rows=[]
  with (self.source/FILES[kind]).open(encoding='utf-8-sig',newline='') as f:
   for i,vals in enumerate(csv.reader(f,delimiter=delimiter),start=1):
    if i==1 and header: continue
    if not vals or not any(v.strip() for v in vals):
     self.note(kind,i,'blank_record',json.dumps(vals,ensure_ascii=False)); continue
    if vals[0].lstrip().startswith('#'):
     self.note(kind,i,'footer_comment',json.dumps(vals,ensure_ascii=False)); continue
    if len(vals)!=len(columns):
     self.note(kind,i,'malformed_field_count',json.dumps(vals,ensure_ascii=False)); continue
    rows.append(dict(zip(columns,vals))|{'source_row':i})
  d=pd.DataFrame(rows)
  self.stats[kind]={'parsed_rows':len(d)}
  return d

 def read_sheet(self, sheet, kind, header, names):
  raw=pd.read_excel(self.source/FILES[kind],sheet_name=sheet,header=header,
                    dtype=str,keep_default_na=False)
  if raw.shape[1]!=len(names): raise ValueError(f'{sheet}: schema width changed')
  raw.columns=names
  raw['source_row']=np.arange(len(raw))+header+2
  keep=clean(raw['patient_id']).str.fullmatch(r'P\d{5}').fillna(False)
  for _,r in raw.loc[~keep].iterrows():
   self.note(sheet,r.source_row,'non_data_excel_row')
  d=raw.loc[keep].copy()
  self.stats[sheet]={'parsed_rows':len(d)}
  return d

 def save(self, d, name):
  path=self.out/(name+'.csv')
  path.parent.mkdir(parents=True,exist_ok=True)
  d.to_csv(path,index=False,encoding='utf-8-sig',date_format='%Y-%m-%dT%H:%M:%S%z')
  self.tables[name]=d

 def validate_keys(self,d,table,keys):
  valid=pd.Series(True,index=d.index)
  for k in keys: valid &= d[k].notna()
  if 'patient_id' in keys: valid &= d.patient_id.str.fullmatch(r'P\d{5}').fillna(False)
  for _,r in d.loc[~valid].iterrows():
   self.note(table,r.source_row,'invalid_key_or_timestamp',r.to_json(force_ascii=False))
  self.stats[table]['invalid_key_rows']=int((~valid).sum())
  return d.loc[valid].copy()

 def dedup(self,d,table,keys,payload):
  # Equivalent rows may differ only in sequence / textual date spelling.
  # Conflicting payloads at one event key are quarantined as a whole.
  eq=d.duplicated(keys+payload,keep='first')
  for _,r in d.loc[eq].iterrows():
   self.note(table,r.source_row,'equivalent_duplicate',r.to_json(force_ascii=False))
  z=d.loc[~eq].copy()
  conflict=z.duplicated(keys,keep=False)
  conflict_keys=z.loc[conflict,keys].drop_duplicates()
  timeline=d[keys].drop_duplicates().merge(conflict_keys.assign(conflicting_event=True),
      how='left',on=keys,validate='one_to_one')
  timeline['conflicting_event']=timeline.conflicting_event.fillna(False).astype(bool)
  self.timelines[table]=timeline
  for _,r in z.loc[conflict].iterrows():
   self.note(table,r.source_row,'conflicting_event_key',r.to_json(force_ascii=False))
  self.stats[table].update(equivalent_duplicates=int(eq.sum()),
    conflicting_rows=int(conflict.sum()),conflicting_keys=len(conflict_keys),
    clean_rows=int((~conflict).sum()))
  return z.loc[~conflict].sort_values(keys).reset_index(drop=True)

 def masters(self):
  p=self.read_sheet('환자목록','master',3,['seq','patient_id','registration_number','age_raw',
       'sex_raw','ward_raw','admitted_at_raw','patient_status','note'])
  p['patient_id']=clean(p.patient_id).str.upper()
  p['age_years']=pd.to_numeric(clean(p.age_raw).str.extract(r'^(?:만\s*)?(\d+)(?:\s*세)?$',expand=False),errors='coerce')
  p['sex']=clean(p.sex_raw).str.upper().map({'M':'male','F':'female','남':'male','여':'female'})
  p['sex_code_unmapped']=clean(p.sex_raw).notna() & p.sex.isna()
  p['ward_raw']=clean(p.ward_raw)
  p['admitted_at']=dates(p.admitted_at_raw,self.tz)
  p['admission_after_snapshot']=p.admitted_at.ge(self.snapshot_end)
  p['snapshot_date']=self.cfg['snapshot_date']
  # Existing patient IDs support joins; direct registration numbers are unnecessary for ML.
  p=p.drop(columns=['registration_number','seq','note'])
  if p.patient_id.duplicated().any(): raise ValueError('Duplicate patient master key: resolve first')
  self.save(p,'clean/patients')
  d=self.read_sheet('장비목록','master',3,['seq','device_id','patient_id','device_type','firmware',
       'installed_at_raw','note'])
  for c in ['device_id','patient_id','device_type','firmware','note']: d[c]=clean(d[c])
  d['installed_at']=dates(d.installed_at_raw,self.tz)
  d['device_id_shared']=d.groupby('device_id').patient_id.transform('nunique').gt(1)
  d['snapshot_date']=self.cfg['snapshot_date']
  d=d.drop(columns='seq')
  if d.duplicated(['patient_id','device_id']).any(): raise ValueError('Duplicate patient-device pair')
  self.save(d,'clean/patient_devices')
  n=self.read_sheet('간호기록','master',3,['seq','patient_id','event_time_raw','event_type','staff','note'])
  n['event_time']=dates(n.event_time_raw,self.tz)
  n['note']=clean(n.note)
  n=n.drop(columns=['seq','staff'])
  self.save(n.sort_values(['patient_id','event_time']),'clean/nursing_events')
  self.p,self.d=p,d

 def gateway(self):
  cols=['source_sequence','patient_id','device_id','event_time_raw','value_1_raw',
        'value_2_raw','reported_unit_raw','value_3_raw','signal_quality_raw','note_raw',
        'secondary_time_raw']
  d=self.read_csv('gateway',cols,';',False)
  for c in ['patient_id','device_id']: d[c]=clean(d[c]).str.upper()
  d['event_time']=dates(d.event_time_raw,self.tz)
  d['secondary_time']=dates(d.secondary_time_raw,self.tz)
  d['secondary_minus_event_seconds']=(d.secondary_time-d.event_time).dt.total_seconds()
  for i in [1,2,3]:
   c=f'value_{i}'
   d[c]=num(d[c+'_raw'])
   d[c+'_parse_failed']=clean(d[c+'_raw']).notna() & d[c].isna()
   d[c+'_missing']=d[c].isna()
  d['reported_unit']=clean(d.reported_unit_raw).str.lower().map({'ml':'mL','rpm':'rpm','%':'%'})
  d['signal_quality']=clean(d.signal_quality_raw).str.upper()
  d['note']=clean(d.note_raw)
  d['schema_confirmed']=bool(self.cfg['gateway_schema_confirmed'])
  d=self.validate_keys(d,'gateway',['patient_id','device_id','event_time'])
  # Keep unit raw in payload: distinct unrecognized tokens must not collapse.
  d=self.dedup(d,'gateway',['patient_id','device_id','event_time'],
        ['value_1','value_2','value_3','reported_unit','signal_quality','note','secondary_time'])
  d=d.merge(self.d[['patient_id','device_id','installed_at','device_id_shared']],
      how='left',on=['patient_id','device_id'],validate='many_to_one',indicator=True)
  d['patient_device_matched']=d['_merge'].eq('both'); d=d.drop(columns='_merge')
  d['before_installation']=d.event_time.lt(d.installed_at)
  d=d.merge(self.p[['patient_id','admitted_at']],on='patient_id',how='left',validate='many_to_one')
  d['before_admission']=d.event_time.lt(d.admitted_at)
  self.save(d,'clean/gateway_events')
  self.g=d

 def motion(self):
  d=self.read_csv('motion',['source_sequence','patient_id','event_time_raw','movement_raw',
       'posture_raw','presence_raw','immobility_raw','exit_raw','note_raw'],'\t')
  d['patient_id']=clean(d.patient_id).str.upper()
  d['event_time']=dates(d.event_time_raw,self.tz)
  d['movement_index']=num(d.movement_raw)
  d['immobility_raw_value']=num(d.immobility_raw)
  d['movement_invalid_negative']=d.movement_index.lt(0)
  d['immobility_invalid_negative']=d.immobility_raw_value.lt(0)
  d.loc[d.movement_invalid_negative,'movement_index']=np.nan
  d.loc[d.immobility_invalid_negative,'immobility_raw_value']=np.nan
  d['movement_parse_failed']=clean(d.movement_raw).notna() & num(d.movement_raw).isna()
  d['immobility_parse_failed']=clean(d.immobility_raw).notna() & num(d.immobility_raw).isna()
  d['posture']=clean(d.posture_raw).str.upper().map(POSTURE)
  d['posture_token']=d.posture.fillna(clean(d.posture_raw).str.upper())
  d['posture_unmapped']=clean(d.posture_raw).notna() & d.posture.isna()
  d['presence']=boolean(d.presence_raw)
  d['exit_flag']=boolean(d.exit_raw)
  d['presence_unmapped']=clean(d.presence_raw).notna() & d.presence.isna()
  d['exit_unmapped']=clean(d.exit_raw).notna() & d.exit_flag.isna()
  d=self.validate_keys(d,'motion',['patient_id','event_time'])
  d=self.dedup(d,'motion',['patient_id','event_time'],
    ['movement_index','immobility_raw_value','posture','presence','exit_flag',
     'posture_token','movement_invalid_negative','immobility_invalid_negative'])
  d=d.merge(self.p[['patient_id','admitted_at']],on='patient_id',how='left',validate='many_to_one')
  d['before_admission']=d.event_time.lt(d.admitted_at)
  d['patient_matched']=d.patient_id.isin(self.p.patient_id)
  self.save(d,'clean/motion_events')
  self.m=d

 def equipment(self):
  d=self.read_csv('equipment',['event_time_raw','device_id','operation','status','error_code',
      'staff','note','patient_id'],',')
  for c in ['device_id','patient_id','error_code','note']: d[c]=clean(d[c])
  d['event_time']=dates(d.event_time_raw,self.tz)
  d=self.validate_keys(d,'equipment',['patient_id','device_id','event_time'])
  # Maintenance logs are discrete events, not one reading per minute.
  # Same-minute operations/errors can legitimately coexist without a source event ID.
  d['same_time_multiple_events']=d.duplicated(['patient_id','device_id','event_time'],keep=False)
  for _,r in d.loc[d.same_time_multiple_events].iterrows():
   self.note('equipment',r.source_row,'same_time_events_review',r.to_json(force_ascii=False),True)
  self.stats['equipment'].update(clean_rows=len(d),same_time_review_rows=int(d.same_time_multiple_events.sum()))
  d=d.sort_values(['patient_id','device_id','event_time','source_row']).reset_index(drop=True)
  pairs=pd.MultiIndex.from_frame(self.d[['patient_id','device_id']])
  d['patient_device_matched']=pd.MultiIndex.from_frame(d[['patient_id','device_id']]).isin(pairs)
  d=d.drop(columns='staff')
  self.save(d,'clean/equipment_events'); self.e=d

 def legacy(self):
  d=self.read_sheet('위험평가','legacy',1,['patient_id','assessed_at_raw','risk_type_raw',
     'legacy_score_raw','legacy_grade','staff','note'])
  d['assessed_at']=dates(d.assessed_at_raw,self.tz)
  d['risk_type']=d.risk_type_raw.map(CATEGORIES)
  d['legacy_score']=num(d.legacy_score_raw)
  d['after_snapshot']=d.assessed_at.ge(self.snapshot_end)
  d['note']=clean(d.note)
  self.save(d.drop(columns='staff'),'clean/legacy_risk_reference')
  l=self.read_sheet('판정이력','legacy',1,['patient_id','label_start_raw','label_end_raw',
     'risk_type_raw','label_raw','label_source','review_status'])
  l['label_start']=dates(l.label_start_raw,self.tz); l['label_end']=dates(l.label_end_raw,self.tz)
  l['risk_type']=l.risk_type_raw.map(CATEGORIES); l['label']=boolean(l.label_raw)
  l['point_label']=l.label_start.eq(l.label_end)
  l['after_snapshot']=l.label_start.ge(self.snapshot_end)
  l['confirmed_manager_label']=l.label_source.eq('관리자판정') & l.review_status.eq('확정')
  l['label_interval_valid']=l.label_start.notna() & l.label_end.ge(l.label_start) & l.label.notna()
  self.save(l,'clean/label_history')
  p=self.read_sheet('통합평가','legacy',1,['patient_id','assessed_at_raw','legacy_total_score_raw',
       'legacy_priority_raw','highest_risk_raw'])
  p['assessed_at']=dates(p.assessed_at_raw,self.tz)
  p['legacy_total_score']=num(p.legacy_total_score_raw)
  p['legacy_priority']=num(p.legacy_priority_raw)
  p['after_snapshot']=p.assessed_at.ge(self.snapshot_end)
  self.save(p,'clean/legacy_priority_reference')
  self.labels=l

 def minute(self):
  mc=['patient_id','event_time','source_row','movement_index','immobility_raw_value','posture',
      'presence','exit_flag','posture_unmapped','movement_invalid_negative','before_admission']
  gc=['patient_id','event_time','device_id','source_row','value_1','value_2','value_3',
      'reported_unit','signal_quality','secondary_time','before_installation','patient_device_matched']
  # Multi-device events must never duplicate motion observations in a patient table.
  g=self.g[gc].copy()
  ambiguous=g.duplicated(['patient_id','event_time'],keep=False)
  if ambiguous.any():
   self.save(g.loc[ambiguous],'quality/multiple_devices_same_patient_time')
   g=g.loc[~ambiguous]
  keys=['patient_id','event_time']
  timeline=self.timelines['motion'].rename(columns={'conflicting_event':'motion_conflict'})
  gt=self.timelines['gateway'].groupby(keys).conflicting_event.max().rename('gateway_conflict').reset_index()
  timeline=timeline.merge(gt,on=keys,how='outer',validate='one_to_one')
  z=timeline.merge(self.m[mc],on=keys,how='left',validate='one_to_one')
  z=z.merge(g,on=keys,how='left',validate='one_to_one',suffixes=('_motion','_gateway'))
  z['motion_observed']=z.source_row_motion.notna()
  z['gateway_observed']=z.source_row_gateway.notna()
  z['motion_conflict']=z.motion_conflict.fillna(False).astype(bool)
  z['gateway_conflict']=z.gateway_conflict.fillna(False).astype(bool)
  z=z.sort_values(keys).reset_index(drop=True)
  # Admission flag also exists for quarantined sensor minutes.
  admission=z.patient_id.map(self.p.set_index('patient_id').admitted_at)
  z['before_admission']=z.event_time.lt(admission)
  z['previous_interval_seconds']=z.groupby('patient_id').event_time.diff().dt.total_seconds()
  z['gap_over_60s']=z.previous_interval_seconds.gt(60)
  z['gateway_missing']=~z.gateway_observed
  z['movement_missing']=z.movement_index.isna()
  z['value_1_missing']=z.value_1.isna()
  z['value_2_missing']=z.value_2.isna()
  z['value_3_missing']=z.value_3.isna()
  # No interpolation, no smoothing, no zero-filling of absent readings.
  self.save(z,'features/patient_sensor_1min')
  self.z=z

 def features(self):
  z=self.z.copy(); freq=f"{self.cfg['window_minutes']}min"
  z['window_start']=z.event_time.dt.floor(freq)
  group=['patient_id','window_start']
  z['movement_zero']=z.movement_index.eq(0).astype(float).where(z.movement_index.notna())
  z['presence_float']=z.presence.astype(float); z['exit_float']=z.exit_flag.astype(float)
  z['quality_poor']=z.signal_quality.eq('POOR').astype(float).where(z.signal_quality.notna())
  prev=z.groupby('patient_id').movement_index.shift()
  z['movement_abs_change']=z.movement_index.sub(prev).abs().where(z.previous_interval_seconds.eq(60))
  z['unmapped_posture_float']=z.posture_unmapped.astype(float).where(z.motion_observed)
  agg={
   'observed_minutes':('event_time','nunique'),
   'motion_count':('motion_observed','sum'),'gateway_count':('gateway_observed','sum'),
   'motion_conflict_count':('motion_conflict','sum'),'gateway_conflict_count':('gateway_conflict','sum'),
   'movement_count':('movement_index','count'),'movement_mean':('movement_index','mean'),
   'movement_std':('movement_index','std'),'movement_min':('movement_index','min'),
   'movement_max':('movement_index','max'),'movement_zero_ratio':('movement_zero','mean'),
   'movement_abs_change_mean':('movement_abs_change','mean'),
   'presence_ratio':('presence_float','mean'),'presence_count':('presence_float','count'),
   'exit_ratio':('exit_float','mean'),'exit_count':('exit_float','count'),
   'immobility_mean_raw_unit':('immobility_raw_value','mean'),
   'immobility_max_raw_unit':('immobility_raw_value','max'),
   'posture_unmapped_ratio':('unmapped_posture_float','mean'),
   'poor_signal_ratio':('quality_poor','mean'),
   'gateway_value_1_mean':('value_1','mean'),'gateway_value_1_std':('value_1','std'),
   'gateway_value_3_mean':('value_3','mean'),'gateway_value_3_std':('value_3','std'),
   'before_admission':('before_admission','max'),'before_installation':('before_installation','max'),
   'last_observed_time':('event_time','max')}
  f=z.groupby(group,observed=True).agg(**agg).reset_index()
  # Unit column location is inferred, not confirmed: retain separate exploratory features.
  for unit,suffix in [('mL','ml'),('rpm','rpm'),('%','percent')]:
   v=z.loc[z.reported_unit.eq(unit)].groupby(group).value_2.agg(['mean','std','count'])
   v=v.rename(columns={c:f'gateway_value_2_reported_{suffix}_{c}' for c in v})
   f=f.merge(v,on=group,how='left',validate='one_to_one')
  f['window_end']=f.window_start+pd.Timedelta(minutes=self.cfg['window_minutes'])
  f['available_at']=f.window_end
  f['expected_samples_assumed']=self.cfg['window_minutes']
  f['motion_coverage']=f.motion_count/f.expected_samples_assumed
  f['gateway_coverage']=f.gateway_count/f.expected_samples_assumed
  f['movement_missing_ratio']=1-f.movement_count/f.expected_samples_assumed
  f['partial_window']=f.observed_minutes.lt(f.expected_samples_assumed)
  # Last-known data from another source is never pulled backwards from the future.
  lag=z.loc[z.secondary_time.notna()].groupby(group).secondary_time.max().rename('latest_secondary_time').reset_index()
  f=f.merge(lag,on=group,how='left',validate='one_to_one')
  f['secondary_after_window']=f.latest_secondary_time.gt(f.window_end)
  f['availability_confirmed']=False  # motion has no ingestion timestamps; replay is provisional
  f['training_eligible']=(f.movement_count.ge(self.cfg['minimum_motion_observations']) &
                         f.motion_coverage.ge(self.cfg['minimum_motion_coverage']))
  if not self.cfg['allow_pre_admission_training']:
   f['training_eligible'] &= ~f.before_admission.fillna(True).astype(bool)
  f['window_id']=f.patient_id+'__'+f.window_start.dt.strftime('%Y%m%dT%H%M%S%z')
  f=f.sort_values(['window_start','patient_id']).reset_index(drop=True)
  self.save(f,'features/patient_features_15min'); self.f=f

 def training(self):
  f=self.f.copy()
  # Global chronological split; a patient's latest train row cannot be future to validation.
  times=np.array(sorted(f.window_start.unique()))
  if len(times)<5: raise ValueError('At least 5 distinct windows required for 3 temporal splits')
  c1=pd.Timestamp(times[max(1,int(len(times)*self.cfg['train_fraction']))])
  c2=pd.Timestamp(times[min(len(times)-1,int(len(times)*(self.cfg['train_fraction']+self.cfg['validation_fraction'])))])
  f['split']=np.select([f.window_start.lt(c1),f.window_start.lt(c2)],['train','validation'],default='test')
  # Movement first-difference uses one preceding minute: purge first boundary window.
  f['purged_boundary']=f.window_start.isin([c1,c2])
  f.loc[f.purged_boundary,'training_eligible']=False
  features=['movement_mean','movement_std','movement_min','movement_max','movement_zero_ratio',
            'movement_abs_change_mean','presence_ratio','exit_ratio']
  fit=f.loc[f.training_eligible & f.split.eq('train'),features]
  if fit.empty: raise ValueError('No training data after quality filters')
  med=fit.median(); active=med.index[med.notna()].tolist()
  med=med[active]; center=med.copy()
  iqr=fit[active].quantile(.75)-fit[active].quantile(.25)
  scale=iqr.mask(iqr.eq(0),1.0)
  raw=f.loc[f.training_eligible,['window_id','patient_id','window_start','window_end','split']+active].copy()
  scaled=raw[['window_id','patient_id','window_start','window_end','split']].copy()
  for col in active:
   scaled[col]=(raw[col].fillna(med[col])-center[col])/scale[col]
   scaled[col+'__missing']=raw[col].isna().astype(int)
  self.save(raw,'ml/motion_features_unscaled')
  for split in ['train','validation','test']:
   self.save(scaled.loc[scaled.split.eq(split)].drop(columns='split'),f'ml/{split}_scaled')
  params={'method':'train-median imputation; (x-train_median)/train_IQR',
    'features':active,'excluded_all_null_features':sorted(set(features)-set(active)),
    'median':med.to_dict(),'center':center.to_dict(),'scale':scale.to_dict(),
    'train_fit_rows':len(fit),'validation_start':c1.isoformat(),'test_start':c2.isoformat(),
    'scope':'motion-only exploratory unsupervised dataset; no claim of normal-only training'}
  (self.out/'ml/preprocessor.json').write_text(json.dumps(params,ensure_ascii=False,indent=2),encoding='utf-8')
  self.save(f[['window_id','patient_id','window_start','window_end','split','training_eligible','purged_boundary']],
       'ml/split_manifest')
  self.f=f; self.params=params

 def label_alignment(self):
  # Point labels attach only to windows AVAILABLE at that exact point, never the later same day.
  l=self.labels.copy()
  right=self.f[['patient_id','window_end','window_id','training_eligible']]
  a=l.merge(right,left_on=['patient_id','label_start'],right_on=['patient_id','window_end'],
       how='left',validate='many_to_one')
  a['eligible_supervised_pair']=(a.confirmed_manager_label & a.label_interval_valid &
      a.point_label & a.window_id.notna() & a.training_eligible.fillna(False).astype(bool) & ~a.after_snapshot)
  a['alignment_status']=np.select([
      ~a.label_interval_valid,~a.point_label,a.window_id.isna(),~a.confirmed_manager_label,
      ~a.training_eligible.fillna(False).astype(bool),a.after_snapshot],
      ['invalid_label','interval_requires_task_definition','no_exact_window_end','not_confirmed_manager',
       'feature_not_eligible','after_snapshot'],default='candidate_not_clinically_validated')
  self.save(a,'quality/label_alignment_audit'); self.a=a

 def report(self):
  z,f=self.z,self.f
  assertions={
    'patient_master_unique':not self.p.patient_id.duplicated().any(),
    'patient_device_pair_unique':not self.d.duplicated(['patient_id','device_id']).any(),
    'minute_patient_time_unique':not z.duplicated(['patient_id','event_time']).any(),
    'window_patient_start_unique':not f.duplicated(['patient_id','window_start']).any(),
    'no_future_event_in_feature':bool((f.last_observed_time<f.window_end).all()),
    'coverage_le_one':bool((f.motion_coverage.le(1)&f.gateway_coverage.le(1)).all()),
    'no_legacy_fields_in_model':not any('legacy' in x or 'label' in x for x in self.params['features']),
    'no_gateway_fields_in_default_model':not any('gateway' in x for x in self.params['features']),
    'no_boundary_window_in_model':not bool((f.purged_boundary & f.training_eligible).any()),
    'original_hashes_unchanged':all(sha(self.source/FILES[k])==v['sha256'] for k,v in self.source_manifest.items()),
  }
  split_ranges={}
  for s in ['train','validation','test']:
   x=f.loc[f.split.eq(s)&f.training_eligible]
   split_ranges[s]={'rows':len(x),'patients':x.patient_id.nunique(),
       'start':str(x.window_start.min()),'end':str(x.window_end.max())}
  for left,right in [('train','validation'),('validation','test')]:
   x=f.loc[f.split.eq(left)&f.training_eligible]; y=f.loc[f.split.eq(right)&f.training_eligible]
   assertions[f'{left}_before_{right}']=bool(x.window_end.max()<=y.window_start.min())
  for s in ['train','validation','test']:
   x=self.tables[f'ml/{s}_scaled'].select_dtypes(include='number')
   assertions[f'{s}_finite']=bool(np.isfinite(x.to_numpy()).all())
  summary={'input_files':self.source_manifest,'processing_counts':self.stats,
    'patients':len(self.p),'patient_device_pairs':len(self.d),'distinct_device_ids':self.d.device_id.nunique(),
    'shared_device_ids':self.d.loc[self.d.device_id_shared,'device_id'].nunique(),
    'shared_device_patient_rows':int(self.d.device_id_shared.sum()),
    'patient_time_rows':len(z),'gateway_matched_minutes':int((z.gateway_observed&z.motion_observed).sum()),
    'gateway_absent_minutes':int(z.gateway_missing.sum()),
    'sensor_time_start':str(z.event_time.min()),'sensor_time_end':str(z.event_time.max()),
    'motion_before_admission_rows':int(self.m.before_admission.sum()),
    'motion_before_admission_patients':self.m.loc[self.m.before_admission,'patient_id'].nunique(),
    'admissions_after_snapshot':int(self.p.admission_after_snapshot.sum()),
    'gateway_before_installation_rows':int(self.g.before_installation.sum()),
    'gateway_secondary_time_different_rows':int(self.g.secondary_minus_event_seconds.ne(0).sum()),
    'posture_unmapped_rows':int(self.m.posture_unmapped.sum()),
    'gateway_unit_missing_rows':int(self.g.reported_unit.isna().sum()),
    'motion_missing_movement_rows':int(self.m.movement_index.isna().sum()),
    'feature_windows':len(f),'eligible_windows':int(f.training_eligible.sum()),
    'exact_label_window_matches':int(self.a.window_id.notna().sum()),
    'eligible_supervised_pairs':int(self.a.eligible_supervised_pair.sum()),
    'point_labels':int(self.labels.point_label.sum()),
    'labels_after_snapshot':int(self.labels.after_snapshot.sum()),
    'split_ranges':split_ranges,'checks':assertions,
    'versions':{'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__}}
  (self.out/'quality/summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,default=int),encoding='utf-8')
  self.save(pd.DataFrame(self.audit),'quality/row_audit')
  columns=[]
  for name,d in self.tables.items():
   for c in d:
    columns.append({'table':name,'column':c,'dtype':str(d[c].dtype),'rows':len(d),
        'missing_rows':int(d[c].isna().sum()),'distinct_values':int(d[c].nunique())})
  pd.DataFrame(columns).to_csv(self.out/'quality/column_profile.csv',index=False,encoding='utf-8-sig')
  if not all(assertions.values()): raise AssertionError({k:v for k,v in assertions.items() if not v})
  print(json.dumps(summary,ensure_ascii=True,default=int))
  return summary

 def run(self):
  self.source_manifest={k:{'file':v,'sha256':sha(self.source/v),'bytes':(self.source/v).stat().st_size}
       for k,v in FILES.items()}
  self.masters(); self.gateway(); self.motion(); self.equipment(); self.legacy()
  self.minute(); self.features(); self.training(); self.label_alignment()
  return self.report()

def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--input-dir',type=Path,required=True)
 parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent)
 parser.add_argument('--config',type=Path,default=Path(__file__).with_name('config.json'))
 args=parser.parse_args()
 cfg=json.loads(args.config.read_text(encoding='utf-8'))
 Pipeline(args.input_dir,args.output_dir,cfg).run()

if __name__=='__main__': main()
