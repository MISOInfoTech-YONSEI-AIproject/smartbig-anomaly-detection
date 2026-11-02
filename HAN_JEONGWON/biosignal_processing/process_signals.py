"""Causal signal processing of already preprocessed minute observations.
python process_signals.py --input-dir ../results_private --output-dir results_private
No physiological channel names or clinical cutoffs are inferred.
"""
from pathlib import Path
import argparse,json,hashlib
import pandas as pd
import numpy as np

CHANNELS={'gateway_channel_1':'value_1','gateway_channel_2':'value_2',
          'gateway_channel_3':'value_3','motion':'movement_index'}

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def process_channel(d,column,cfg):
 z=d[['patient_id','event_time','device_id','reported_unit','signal_quality',column,
      'gateway_conflict','motion_conflict','before_admission']].copy()
 z=z.rename(columns={column:'raw_value'})
 gateway=column!='movement_index'
 z['channel']=column
 if not gateway:z['device_id']='motion_device_unavailable'
 z['device_id']=z.device_id.fillna('device_unknown')
 z['unit_group']=z.reported_unit.fillna('unit_unknown') if column=='value_2' else 'unit_unconfirmed'
 z['conflict']=z.gateway_conflict if gateway else z.motion_conflict
 z['quality_accepted']=z.signal_quality.isin(cfg['accepted_gateway_quality']) if gateway else True
 z['unit_accepted']=z.reported_unit.notna() if column=='value_2' else True
 z['valid_input']=z.raw_value.notna() & np.isfinite(z.raw_value) & ~z.conflict & z.quality_accepted & z.unit_accepted
 z['input_missing']=z.raw_value.isna()
 z['quality_rejected']=~z.quality_accepted
 z['unit_rejected']=~z.unit_accepted
 z['filtered_input']=z.raw_value.where(z.valid_input)
 dt=z.groupby('patient_id').event_time.diff().dt.total_seconds()
 prevvalid=z.valid_input.shift(fill_value=False)
 same_patient=z.patient_id.eq(z.patient_id.shift())
 same_device=z.device_id.eq(z.device_id.shift())
 same_unit=z.unit_group.eq(z.unit_group.shift())
 z['segment_start']=~(same_patient & same_device & same_unit & prevvalid & z.valid_input & dt.eq(cfg['sample_interval_seconds']))
 z['segment_id']=z.segment_start.cumsum()
 # Invalid records remain on the timeline but never participate in filtering.
 valid=z.loc[z.valid_input].copy()
 groups=valid.groupby('segment_id',sort=False).filtered_input
 valid['segment_age_samples']=groups.cumcount()+1
 valid['median_trailing']=groups.transform(lambda s:s.rolling(cfg['trailing_median_samples'],min_periods=cfg['trailing_median_samples']).median())
 # EWMA uses only current and earlier median values within the same valid segment.
 valid['smoothed']=valid.groupby('segment_id',sort=False).median_trailing.transform(lambda s:s.ewm(alpha=cfg['ewma_alpha'],adjust=False,min_periods=1).mean())
 valid['delta_raw_per_minute']=groups.diff()/(cfg['sample_interval_seconds']/60)
 n=cfg['past_baseline_samples']
 past=groups.shift()
 gr=past.groupby(valid.segment_id,sort=False)
 valid['past_median']=gr.transform(lambda s:s.rolling(n,min_periods=n).median())
 q1=gr.transform(lambda s:s.rolling(n,min_periods=n).quantile(.25))
 q3=gr.transform(lambda s:s.rolling(n,min_periods=n).quantile(.75))
 valid['past_iqr']=q3-q1
 valid['spike_candidate']=(valid.raw_value.lt(q1-cfg['past_spike_iqr_multiplier']*valid.past_iqr)|valid.raw_value.gt(q3+cfg['past_spike_iqr_multiplier']*valid.past_iqr)) & valid.past_iqr.gt(0)
 valid['departure_from_flat_baseline']=valid.past_iqr.eq(0)&valid.raw_value.sub(valid.past_median).abs().gt(cfg['flatline_tolerance'])
 change=valid.groupby('segment_id').raw_value.diff().abs().gt(cfg['flatline_tolerance'])|valid.segment_id.ne(valid.segment_id.shift())
 valid['flatline_run_samples']=valid.groupby(change.cumsum()).cumcount()+1
 valid['flatline_candidate']=valid.flatline_run_samples.ge(cfg['flatline_samples'])
 valid['residual_raw_minus_smoothed']=valid.raw_value-valid.smoothed
 derived=[x for x in valid if x not in z]
 z=z.join(valid[derived])
 for c in ['spike_candidate','departure_from_flat_baseline','flatline_candidate']:z[c]=z[c].fillna(False).astype(bool)
 z['filter_warmup']=z.valid_input & z.smoothed.isna()
 z['processing_status']=np.select([z.conflict,z.input_missing,z.quality_rejected,z.unit_rejected,z.filter_warmup],
  ['conflict','missing','quality_rejected','unit_unconfirmed','filter_warmup'],default='processed')
 # Never create output at an absent measurement, even during warmup or missing gaps.
 assert z.loc[~z.valid_input,'smoothed'].isna().all()
 return z

def features(z,cfg):
 x=z.copy();freq=f"{cfg['feature_window_minutes']}min"
 x['window_start']=x.event_time.dt.floor(freq)
 x['delta_abs']=x.delta_raw_per_minute.abs()
 x['residual_sq']=x.residual_raw_minus_smoothed**2
 x['raw_for_features']=x.raw_value.where(x.valid_input)
 keys=['patient_id','device_id','channel','unit_group','window_start']
 f=x.groupby(keys,dropna=False,sort=False).agg(
  records=('raw_value','size'),valid_count=('valid_input','sum'),smoothed_count=('smoothed','count'),
  raw_mean=('raw_for_features','mean'),raw_std=('raw_for_features','std'),raw_min=('raw_for_features','min'),raw_max=('raw_for_features','max'),
  smoothed_mean=('smoothed','mean'),smoothed_std=('smoothed','std'),
  mean_abs_delta_per_minute=('delta_abs','mean'),mean_signed_delta_per_minute=('delta_raw_per_minute','mean'),
  residual_mse=('residual_sq','mean'),spike_candidate_count=('spike_candidate','sum'),
  flatline_candidate_count=('flatline_candidate','sum'),flat_baseline_departure_count=('departure_from_flat_baseline','sum'),
  conflict_count=('conflict','sum'),missing_count=('input_missing','sum'),quality_rejected_count=('quality_rejected','sum'),
  unit_rejected_count=('unit_rejected','sum'),filter_warmup_count=('filter_warmup','sum'),
  before_admission=('before_admission','max'),last_event_time=('event_time','max')).reset_index()
 f['window_end']=f.window_start+pd.Timedelta(minutes=cfg['feature_window_minutes'])
 f['residual_rms']=np.sqrt(f.pop('residual_mse'))
 f['raw_range']=f.raw_max-f.raw_min
 f['expected_count_assumed']=cfg['feature_window_minutes']*60/cfg['sample_interval_seconds']
 f['coverage']=f.valid_count/f.expected_count_assumed
 f['quality_eligible']=f.valid_count.ge(cfg['minimum_valid_samples']) & ~f.before_admission.fillna(True)
 f['channel_semantics_confirmed']=False
 f['clinical_model_eligible']=False
 return f

def run(args):
 root=args.output_dir;root.mkdir(parents=True,exist_ok=True)
 for name in ['signals','features','quality','examples']:(root/name).mkdir(exist_ok=True)
 cfg=json.loads(args.config.read_text(encoding='utf-8'))
 if any(v is not None for v in cfg['channel_meanings'].values()):
  raise ValueError('Confirmed physiological mapping requires explicit code/units review before enabling clinical labels.')
 source=args.input_dir/'features/patient_sensor_1min.csv'
 cols=['patient_id','event_time','device_id','reported_unit','signal_quality','value_1','value_2','value_3','movement_index','gateway_conflict','motion_conflict','before_admission']
 before=digest(source)
 d=pd.read_csv(source,usecols=cols);d.event_time=pd.to_datetime(d.event_time)
 d=d.sort_values(['patient_id','event_time']).reset_index(drop=True)
 assert not d.duplicated(['patient_id','event_time']).any()
 intervals=d.groupby('patient_id').event_time.diff().dt.total_seconds().dropna()
 checks={'timestamps_monotone_per_patient':bool(intervals.gt(0).all())}
 summary={'source_sha256':before,'source_rows':len(d),'patients':d.patient_id.nunique(),
  'interval_counts_seconds':{str(k):int(v) for k,v in intervals.value_counts().items()},
  'sampling_hz_observed':1/float(intervals.median()),'nyquist_hz_if_uniform':1/(2*float(intervals.median())),
  'channel_meanings_confirmed':False,'channels':{}}
 examples=[];allfeatures=[]
 for name,col in CHANNELS.items():
  print('Processing '+name,flush=True)
  z=process_channel(d,col,cfg);f=features(z,cfg)
  z.to_csv(root/'signals'/f'{name}.csv.gz',index=False,encoding='utf-8-sig',compression='gzip',date_format='%Y-%m-%dT%H:%M:%S%z')
  f.to_csv(root/'features'/f'{name}_15min.csv',index=False,encoding='utf-8-sig',date_format='%Y-%m-%dT%H:%M:%S%z')
  checks[name+'_rows_preserved']=len(z)==len(d)
  checks[name+'_raw_values_preserved']=bool(np.allclose(z.raw_value,d[col],equal_nan=True))
  checks[name+'_invalid_output_missing']=bool(z.loc[~z.valid_input,'smoothed'].isna().all())
  checks[name+'_no_future_in_windows']=bool((f.last_event_time<f.window_end).all())
  checks[name+'_no_cross_gap_difference']=bool(z.loc[z.segment_start,'delta_raw_per_minute'].isna().all())
  checks[name+'_no_output_before_warmup']=bool(z.loc[z.segment_age_samples.lt(cfg['trailing_median_samples']),'smoothed'].isna().all())
  summary['channels'][name]={'input_rows':len(z),'valid_rows':int(z.valid_input.sum()),'filtered_rows':int(z.smoothed.notna().sum()),
    'spike_candidate_rows':int(z.spike_candidate.sum()),'flatline_candidate_rows':int(z.flatline_candidate.sum()),
    'feature_rows':len(f),'quality_eligible_windows':int(f.quality_eligible.sum()),'status_counts':z.processing_status.value_counts().to_dict()}
  # Pick the longest valid segment as an actual, non-synthetic illustration.
  segment=z.loc[z.valid_input].groupby('segment_id').size().idxmax()
  example=z.loc[z.segment_id.eq(segment)].copy();example['output_channel']=name
  examples.append(example);allfeatures.append(f)
 pd.concat(examples,ignore_index=True).to_csv(root/'examples/signal_examples.csv',index=False,encoding='utf-8-sig')
 pd.concat(allfeatures,ignore_index=True).to_csv(root/'features/all_channels_15min.csv',index=False,encoding='utf-8-sig',date_format='%Y-%m-%dT%H:%M:%S%z')
 checks['source_unchanged']=before==digest(source)
 summary['checks']=checks
 (root/'quality/summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,default=int),encoding='utf-8')
 assert all(checks.values()),checks
 print(json.dumps(summary,ensure_ascii=True,default=int),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--input-dir',type=Path,default=Path(__file__).resolve().parent.parent/'results_private')
 p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent/'results_private')
 p.add_argument('--config',type=Path,default=Path(__file__).with_name('config.json'))
 run(p.parse_args())
