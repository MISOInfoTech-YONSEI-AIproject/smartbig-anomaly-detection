"""Signal processing, temporal holdout, and fixed-length masked model inputs.

Run from this folder: python pipeline.py --data-dir /path/to/five/files --output-dir results_private
All defaults are analysis hypotheses, not company-confirmed device specifications.
"""
from __future__ import annotations
import argparse, hashlib, json, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
from conflicts import resolve_bins, field_audit
from filters import filter_signal, trailing_hampel_flag, observation_age, max_missing_run, CAUSAL, OFFLINE

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import preprocess as base
from date_policy import normalize_with_period
from evidence import startup_status, write_evidence

SPECS={
 'motion':{'keys':['환자번호'],'time':'측정일시','seq':'NO','values':['움직임지수'], 'states':['재실','이탈','자세']},
 'gateway':{'keys':['c02','c03'],'time':'c04','seq':'c01','values':['c05','c06','c08'], 'states':['c07','c09']}
}

def dump_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def csv(d,path):base.save_csv(d,path)

def align_table(d,name,cfg):
    """Collapse identical payloads and mask conflicts according to explicit policy.
    ceil sends off-grid samples to the next grid time, never into the past.
    provenance stores every raw row, including exact duplicate repeats.
    """
    spec=SPECS[name];keys=spec['keys'];time=spec['time'];step=cfg['grid_seconds']
    valid=d[keys+[time]].notna().all(axis=1)
    q=d.loc[valid].copy();q['_bin']=q[time].dt.ceil(f'{step}s')
    q['_delay']=(q['_bin']-q[time]).dt.total_seconds()
    payload=[c for c in d if not c.startswith('_') and c!=spec['seq']]
    one,unique=resolve_bins(q,payload,keys,time,name,cfg.get('duplicate_policy','row_mask'))
    one=one.reset_index()
    one['record_present']=True
    frames=[];summary=[]
    for key,g in one.groupby(keys,sort=True,dropna=False):
        key=key if isinstance(key,tuple) else (key,)
        idx=pd.date_range(g['_bin'].min(),g['_bin'].max(),freq=f'{step}s')
        if len(idx)>525600:raise ValueError('One stream exceeds one year: inspect timestamp parsing before densifying.')
        a=g.set_index('_bin').reindex(idx)
        a.index.name='time';a=a.reset_index()
        for k,v in zip(keys,key):a[k]=v
        a['patient']=str(key[0]);a['stream_id']=name+':'+':'.join(map(str,key))
        for c in ['conflict','record_present','alignment_time_conflict']+[c for c in a if c.startswith(('conflict__','masked__'))]:a[c]=a[c].astype('boolean').fillna(False).astype(bool)
        for c in ['source_rows','versions']:a[c]=a[c].fillna(0).astype(int)
        a['inserted_time']=~a['record_present']
        for col in spec['values']+(['부동시간'] if name=='motion' else []):a[col]=pd.to_numeric(a[col],errors='coerce').astype(float)
        frames.append(a)
        summary.append({'table':name,'stream_id':a.stream_id.iloc[0],'grid_rows':len(a),'inserted_rows':int(a.inserted_time.sum()),'conflict_bins':int(a.conflict.sum())})
    if not frames:raise ValueError(f'No valid streams: {name}')
    aligned=pd.concat(frames,ignore_index=True)
    statuses=one[keys+['_bin','conflict','source_rows','versions','masked_fields','alignment_time_conflict']]
    provenance=q[['_row_id','_source_row']+keys+[time,'_bin','_delay']].merge(statuses,on=keys+['_bin'],validate='many_to_one')
    provenance['disposition']=np.where(provenance.conflict,'conflicting_bin_fields_audited',np.where(provenance.source_rows.gt(1),'identical_payload_collapsed','retained'))
    summary=pd.DataFrame(summary)
    overall={'table':name,'input_rows':len(d),'invalid_key_or_time_rows':int((~valid).sum()),
      'duplicate_policy':cfg.get('duplicate_policy','row_mask') if name=='motion' else 'row_mask_gateway_semantics_unconfirmed',
      'grid_rows':len(aligned),'inserted_rows':int(aligned.inserted_time.sum()),
      'identical_excess_rows':len(q)-len(unique),'conflict_bins':int(one.conflict.sum()),
      'conflict_source_rows':int(one.loc[one.conflict,'source_rows'].sum()),
      'off_grid_rows':int(q['_delay'].gt(0).sum()),'max_alignment_delay_seconds':float(q['_delay'].max())}
    return aligned,provenance,summary,overall

def split_times(m,cfg):
    lo,hi=m.time.min(),m.time.max();span=hi-lo
    c1=(lo+span*cfg['train_fraction']).floor('min')
    c2=(lo+span*(cfg['train_fraction']+cfg['validation_fraction'])).floor('min')
    return {'train_end':c1.isoformat(),'validation_end':c2.isoformat(),'purge_minutes':cfg['purge_minutes'],
            'strategy':'global_chronological_70_15_15_elapsed_time_with_purge','min_time':lo.isoformat(),'max_time':hi.isoformat()}

def assign_split(times,plan):
    c1=pd.Timestamp(plan['train_end']);c2=pd.Timestamp(plan['validation_end']);p=pd.Timedelta(minutes=plan['purge_minutes'])
    return np.select([times.lt(c1),times.ge(c1+p)&times.lt(c2),times.ge(c2+p)],['train','validation','test'],default='purged')

def context_boundary(g,name,cfg):
    states=SPECS[name]['states'].copy()
    if name=='motion' and not cfg['reset_at_posture_change']:states.remove('자세')
    s=g[states].astype('string')
    unknown=s.isna().any(axis=1)
    changed=s.fillna('<NA>').ne(s.shift().fillna('<NA>')).any(axis=1)
    # Unknown contexts reset both entering and exiting, so they cannot bridge runs.
    return (changed|unknown|unknown.shift(fill_value=True)|g.conflict|g.conflict.shift(fill_value=True)).to_numpy(bool)

def process_signals(aligned,name,cfg,plan):
    d=aligned.copy();d['split']=assign_split(d.time,plan);frames=[];metrics=[]
    for _,g in d.groupby(['stream_id','split'],sort=False):
        g=g.sort_values('time').copy();boundary=context_boundary(g,name,cfg)
        boundary |= g.time.diff().dt.total_seconds().ne(cfg['grid_seconds']).to_numpy()
        g['filter_boundary']=boundary
        for col in SPECS[name]['values']:
            x=g[col].to_numpy(float);filter_x=x.copy()
            if name=='gateway':
                # Until unit scope is confirmed, all three channels honor c07.
                allow=g.c07.isin(['ml','%','rpm']) & g.c09.notna() & ~g.c09.eq('INVALID')
                filter_x[~allow.to_numpy(bool)]=np.nan
            else:
                allow=g[['재실','이탈','자세']].notna().all(axis=1)
                filter_x[~allow.to_numpy(bool)]=np.nan
            output=filter_signal(filter_x,boundary,cfg['grid_seconds'])
            support,status=startup_status(filter_x,boundary)
            g[col+'__ma3_support_count']=support
            g[col+'__ma3_status']=status
            for method,z in output.items():g[col+'__'+method]=z
            g[col+'__residual_ma3']=x-output['ma3']
            g[col+'__hampel_candidate']=trailing_hampel_flag(filter_x,boundary)
            g[col+'__age_seconds']=observation_age(x,cfg['grid_seconds'])
            g[col+'__delta']=np.r_[np.nan,np.diff(x)]
            g.loc[boundary,col+'__delta']=np.nan
        if name=='motion':
            # Compare smoothing across status changes, without mixing people,
            # missing values, duplicate conflicts, time gaps, or split boundaries.
            continuity=(g.time.diff().dt.total_seconds().ne(cfg['grid_seconds']) | g.conflict | g.conflict.shift(fill_value=True)).to_numpy()
            observed_filters=filter_signal(g['움직임지수'].to_numpy(float),continuity,cfg['grid_seconds'])
            for method in CAUSAL+OFFLINE:g['움직임지수__'+method+'_observed_run']=observed_filters[method]
            g['motion_residual_observed_run']=g['움직임지수']-g['움직임지수__ma3_observed_run']
            g['context_change']=boundary
            g['immobility_delta']=g['부동시간'].diff()
            g.loc[boundary,'immobility_delta']=np.nan
            g['immobility_reset_candidate']=g['immobility_delta'].lt(0)
        frames.append(g)
    result=pd.concat(frames,ignore_index=True)
    for col in SPECS[name]['values']:
        # c06 cannot be summarized across different unit strings.
        units=[('all',result)] if name=='motion' else [(u,g) for u,g in result.groupby('c07',dropna=False)]
        for unit,part in units:
            methods=CAUSAL+OFFLINE
            if name=='motion':methods=methods+tuple(x+'_observed_run' for x in CAUSAL+OFFLINE)
            for method in methods:
                x=part[col].to_numpy(float);y=part[col+'__'+method].to_numpy(float);ok=np.isfinite(x)&np.isfinite(y)
                zeros=ok&(x==0)
                metrics.append({'table':name,'column':col,'unit_context':str(unit),'method':method,'offline':'offline' in method,
                    'observed_n':int(np.isfinite(x).sum()),'filtered_n':int(ok.sum()),
                    'coverage':float(ok.sum()/max(1,np.isfinite(x).sum())),
                    'changed_n':int((ok&~np.isclose(x,y,rtol=1e-7,atol=1e-9,equal_nan=True)).sum()),
                    'mae_vs_observation_not_truth':float(np.mean(np.abs(x[ok]-y[ok]))) if ok.any() else None,
                    'observed_zeros_compared':int(zeros.sum()),'zeros_changed_n':int((zeros&~np.isclose(y,0,atol=1e-9)).sum())})
    return result,pd.DataFrame(metrics)

def feature_frame(m):
    f=pd.DataFrame(index=m.index)
    for source,target in [('움직임지수','motion_raw'),('움직임지수__ma3','motion_ma3'),('움직임지수__ema3','motion_ema3'),
                          ('움직임지수__residual_ma3','motion_residual_ma3'),('움직임지수__delta','motion_delta'),('움직임지수__age_seconds','observation_age_seconds')]:
        f[target]=pd.to_numeric(m[source],errors='coerce').astype(float)
    f['observation_age_seconds']=f.observation_age_seconds.mask(f.observation_age_seconds.lt(0))
    f['motion_ma3_observed_run']=m['움직임지수__ma3_observed_run'].astype(float)
    f['motion_residual_observed_run']=m['motion_residual_observed_run'].astype(float)
    f['context_change']=m['context_change'].astype(float)
    for source,target in [('재실','occupancy'),('이탈','exit')]:
        f[target]=m[source].map({'0':0.,'1':1.})
    postures=['SUPINE','LEFT_LATERAL','RIGHT_LATERAL','PRONE','SITTING','STANDING','UPRIGHT']+[str(i) for i in range(1,7)]
    for p in postures:
        f['posture_'+p]=m['자세'].eq(p).astype('boolean').astype(float).mask(m['자세'].isna())
    f['posture_unmapped']=((~m['자세'].isin(postures))&m['자세'].notna()).astype(float)
    f['record_present']=m.record_present.astype(float)
    f['duplicate_conflict']=m.conflict.astype(float)
    f['hampel_candidate']=m['움직임지수__hampel_candidate'].astype(float)
    # No IDs, risk scores, retrospective labels, gateway unknown physical values.
    return f

def fit_scaler(features,train_mask):
    train=features.loc[train_mask]
    if train.empty:raise ValueError('No training rows')
    center=train.median();q=train.quantile([.25,.75]);scale=q.loc[.75]-q.loc[.25]
    enabled=train.notna().any();scale=scale.where(scale.gt(0),1).fillna(1);center=center.fillna(0)
    return {'features':list(features),'center':center.to_dict(),'scale':scale.to_dict(),
            'enabled':enabled.to_dict(),'fit_scope':'only chronological train rows; median/IQR; no clipping',
            'training_rows':len(train)}

def transform(features,scaler):
    f=features[scaler['features']].copy();f.loc[:,[c for c in f if not scaler['enabled'][c]]]=np.nan
    mask=f.notna().to_numpy(bool);z=(f-pd.Series(scaler['center']))/pd.Series(scaler['scale'])
    # Zero here means standardized training median, not a fabricated sensor zero.
    return z.fillna(0).to_numpy(np.float32),mask

def make_windows(m,features,scaler,cfg,outdir):
    values,masks=transform(features,scaler);length=cfg['window_samples'];stride=cfg['stride_samples']
    arrays={s:[] for s in ['train','validation','test']};metadata=[];rejected=[]
    for (stream,split),g in m.groupby(['stream_id','split'],sort=True):
        if split=='purged':continue
        # A split may not be continuous in general: never span absent clock periods.
        block=g.time.diff().dt.total_seconds().ne(cfg['grid_seconds']).cumsum()
        for _,seg in g.groupby(block):
            idx=seg.index.to_numpy()
            for start in range(0,len(idx),stride):
                ids=idx[start:start+length];part=m.loc[ids];raw=part['움직임지수'].to_numpy(float);n=len(ids)
                reasons=[]
                if n<cfg['minimum_real_samples']:reasons.append('too_short')
                if np.isfinite(raw).mean()<cfg['minimum_observed_fraction']:reasons.append('low_observation_coverage')
                if max_missing_run(raw)>cfg['maximum_missing_run']:reasons.append('long_missing_run')
                if cfg.get('reject_conflicted_windows',True) and part.conflict.any():reasons.append('duplicate_conflict')
                record={'stream_id':stream,'patient':part.patient.iloc[0],'split':split,'start':part.time.iloc[0].isoformat(),
                        'end':part.time.iloc[-1].isoformat(),'real_samples':n,'observed_fraction':float(np.isfinite(raw).mean()),
                        'conflict_samples':int(part.conflict.sum()),
                        'retained_consensus_samples':int((part.conflict & part['움직임지수'].notna()).sum())}
                if reasons:rejected.append({**record,'reasons':';'.join(reasons)});continue
                z=np.zeros((length,len(features.columns)),np.float32);fm=np.zeros_like(z,dtype=bool);tm=np.zeros(length,bool)
                z[:n]=values[ids];fm[:n]=masks[ids];tm[:n]=True
                arrays[split].append((z,fm,tm))
                metadata.append({**record,'array_index':len(arrays[split])-1,'right_padding':length-n})
    shapes={}
    for split,a in arrays.items():
        if a:X,M,T=map(np.stack,zip(*a))
        else:X=np.zeros((0,length,len(features.columns)),np.float32);M=np.zeros_like(X,bool);T=np.zeros((0,length),bool)
        y=np.full(len(X),-1,np.int8);label_mask=np.zeros(len(X),bool)
        np.savez_compressed(Path(outdir)/f'{split}.npz',X=X,feature_mask=M,time_mask=T,y=y,label_mask=label_mask,feature_names=np.array(features.columns,dtype=str))
        shapes[split]=list(X.shape)
    meta_cols=['stream_id','patient','split','start','end','real_samples','observed_fraction','conflict_samples','retained_consensus_samples']
    return pd.DataFrame(metadata,columns=meta_cols+['array_index','right_padding']),pd.DataFrame(rejected,columns=meta_cols+['reasons']),shapes

def validate(m,features,scaler,metadata,shapes,cfg,plan,outdir):
    checks=[]
    def check(name,ok,detail=''):checks.append({'check':name,'passed':bool(ok),'detail':str(detail)})
    check('unique_patient_grid',not m.duplicated(['patient','time']).any())
    check('all_grid_times_aligned',(m.time.astype('int64')%(cfg['grid_seconds']*10**9)==0).all())
    check('disputed_motion_masked',m.loc[m['masked__움직임지수'],'움직임지수'].isna().all())
    check('no_offline_features',not any('offline' in c for c in features))
    check('no_identity_or_label_features',not any(c in features for c in ['patient','환자번호','점수','판정','c05','c06','c08']))
    check('scaler_training_only',scaler['training_rows']==int(m.split.eq('train').sum()))
    # Recompute independently for a concrete train-only median check.
    check('training_median_matches',np.isclose(scaler['center']['motion_raw'],m.loc[m.split.eq('train'),'움직임지수'].median()))
    for split in ['train','validation','test']:
        with np.load(Path(outdir)/f'{split}.npz',allow_pickle=False) as a:
            X=a['X'];M=a['feature_mask'];T=a['time_mask'];meta=metadata.loc[metadata.split.eq(split)] if not metadata.empty else metadata
            check(split+'_finite_tensor',np.isfinite(X).all())
            check(split+'_nonempty',len(X)>0,len(X))
            check(split+'_fixed_length',X.shape[1]==cfg['window_samples'])
            check(split+'_masked_storage_zero',(X[~M]==0).all())
            check(split+'_padding_mask',(~M[~T]).all())
            check(split+'_no_fabricated_labels',(a['y']==-1).all() and not a['label_mask'].any())
            check(split+'_metadata_count',len(meta)==len(X))
    for stream,g in metadata.groupby('stream_id'):
        g=g.sort_values('start');ends=pd.to_datetime(g.end);starts=pd.to_datetime(g.start)
        if len(g)>1 and not (starts.iloc[1:].to_numpy()>ends.iloc[:-1].to_numpy()).all():
            check('windows_nonoverlapping',False,stream);break
    else:check('windows_nonoverlapping',True)
    check('global_temporal_order',m.loc[m.split.eq('train'),'time'].max()<m.loc[m.split.eq('validation'),'time'].min()<m.loc[m.split.eq('test'),'time'].min())
    return pd.DataFrame(checks)

def run(data_dir,outdir,config=None):
    cfg=json.loads((HERE/'config.json').read_text());cfg.update(config or {})
    if cfg['grid_seconds']!=60:raise ValueError('This validated pipeline uses a 60-second grid. Review aliasing/aggregation before changing it.')
    if cfg['stride_samples']<cfg['window_samples']:raise ValueError('Use nonoverlapping windows in this evaluation export.')
    if not 1<=cfg['minimum_real_samples']<=cfg['window_samples']:raise ValueError('Invalid window/minimum length')
    if not 0<cfg['minimum_observed_fraction']<=1 or cfg['maximum_missing_run']<0:raise ValueError('Invalid missing-data criteria')
    if not 0<cfg['train_fraction']<cfg['train_fraction']+cfg['validation_fraction']<1:raise ValueError('Invalid split fractions')
    root=Path(outdir)
    for d in ['normalized','aligned','signals','audit','summary','model_input','figures']: (root/d).mkdir(parents=True,exist_ok=True)
    raw,layout,manifest=base.read_sources(data_dir)
    clean,audit,flags,date_detail,date_summary=normalize_with_period(raw,base,cfg)
    csv(date_detail,root/'audit/measurement_date_decisions.csv.gz')
    csv(date_summary,root/'summary/measurement_date_summary.csv')
    for name,d in clean.items():csv(d,root/f'normalized/{name}.csv.gz')
    csv(pd.DataFrame([{'table':name,'rows':len(d),'processing':'continuous signal comparison' if name in SPECS else 'format normalization; event/static/label table not smoothed'} for name,d in clean.items()]),root/'summary/table_processing_scope.csv')
    csv(manifest,root/'input_manifest.csv');csv(layout,root/'audit/layout.csv.gz');csv(audit,root/'audit/normalization_changes.csv.gz');csv(flags,root/'audit/normalization_flags.csv.gz')
    aligned={};alignment=[]
    for name in SPECS:
        spec=SPECS[name]
        valid=clean[name][spec['keys']+[spec['time']]].notna().all(axis=1)
        excluded=clean[name].loc[~valid].copy()
        excluded['_exclusion_reason']='invalid_entity_key_or_measurement_date; see measurement_date_decisions'
        csv(excluded,root/f'audit/{name}_alignment_excluded.csv.gz')
        a,p,s,o=align_table(clean[name],name,cfg);aligned[name]=a;alignment.append(o)
        fa=field_audit(a,name);csv(fa,root/f'audit/{name}_duplicate_fields.csv.gz')
        csv(fa.groupby(['table','field','reason'],dropna=False).size().rename('bins').reset_index(),root/f'summary/{name}_duplicate_fields.csv')
        csv(a,root/f'aligned/{name}_1min.csv.gz');csv(p,root/f'audit/{name}_row_provenance.csv.gz');csv(s,root/f'audit/{name}_streams.csv.gz')
        print(f'{name}: {len(a):,} aligned rows',flush=True)
    plan=split_times(aligned['motion'],cfg);dump_json(root/'split_plan.json',plan)
    processed={};comparisons=[]
    for name in SPECS:
        s,c=process_signals(aligned[name],name,cfg,plan);processed[name]=s;comparisons.append(c)
        csv(s,root/f'signals/{name}_signals.csv.gz');print(f'{name}: filters complete',flush=True)
        # Lossless long-form change log for actual finite filter outputs.
        audits=[]
        for col in SPECS[name]['values']:
            methods=CAUSAL+OFFLINE
            if name=='motion':methods=methods+tuple(x+'_observed_run' for x in CAUSAL+OFFLINE)
            for method in methods:
                after=s[col+'__'+method];ok=after.notna() & ~np.isclose(s[col],after,rtol=1e-7,atol=1e-9,equal_nan=True)
                t=s.loc[ok,['stream_id','time','split',col]].rename(columns={col:'before'}).copy();t['after']=after.loc[ok];t['column']=col;t['reason']=method+'_derived_channel_raw_preserved';audits.append(t)
        csv(pd.concat(audits,ignore_index=True),root/f'audit/{name}_filter_changes.csv.gz')
    m=processed['motion'];f=feature_frame(m);scaler=fit_scaler(f,m.split.eq('train'))
    dump_json(root/'model_input/scaler.json',scaler)
    meta,rejected,shapes=make_windows(m,f,scaler,cfg,root/'model_input')
    csv(meta,root/'model_input/window_metadata.csv.gz');csv(rejected,root/'audit/rejected_windows.csv.gz')
    check=validate(m,f,scaler,meta,shapes,cfg,plan,root/'model_input')
    csv(check,root/'summary/validation_checks.csv')
    csv(pd.DataFrame(alignment),root/'summary/alignment_summary.csv')
    csv(pd.concat(comparisons,ignore_index=True),root/'summary/filter_comparison.csv')
    split_counts=pd.DataFrame([{'split':s,'windows':shape[0],'length':shape[1],'features':shape[2]} for s,shape in shapes.items()]);csv(split_counts,root/'summary/model_input_shapes.csv')
    reasons=rejected.assign(reason=rejected.reasons.str.split(';')).explode('reason').groupby(['split','reason']).size().rename('windows').reset_index() if len(rejected) else pd.DataFrame(columns=['split','reason','windows'])
    csv(reasons,root/'summary/window_rejections.csv')
    coverage=pd.DataFrame({'feature':f.columns,'available_rows':f.notna().sum().to_numpy(),'availability':f.notna().mean().to_numpy(),'enabled_from_train':[scaler['enabled'][c] for c in f]});csv(coverage,root/'summary/feature_coverage.csv')
    dump_json(root/'config_used.json',cfg)
    dump_json(root/'environment.json',{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':__import__('scipy').__version__})
    dump_json(root/'code_manifest.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(base.__file__),*sorted(HERE.glob('*.py')),HERE/'config.json']})
    readiness={'tensor_structure_valid':bool(check.passed.all()),'supervised_labels_ready':False,
      'gateway_semantics_confirmed':False,'input_scope':'motion only; gateway processed separately for exploratory review',
      'default_signal_representation':'raw + causal strict-context MA3/EMA3 + observed-run MA3 + residuals + masks; no observation replacement',
      'shapes':shapes,'checks_passed':int(check.passed.sum()),'checks_total':len(check),
      'measurement_period':cfg['measurement_period'],
      'patient_group_split':'Deferred to modeling, per user decision; current chronological split is retained and patient overlap is audited.',
      'startup_policy':'Under 3 valid consecutive samples is marked warmup; no provisional estimate or gap filling is added.',
      'label_policy':'Candidate review only; no automatically approved training labels.',
      'remaining':['event labels and timing','gateway channel and unit definitions','device assignment validity','validate filter settings on confirmed events'],
      'modeling_schedule':'After obtaining and confirming usable data; 11/13 paper-submission interim-report deadline per meeting feedback.'}
    from quality_audit import audit_inputs
    audit_inputs(root)
    write_evidence(root,processed,cfg,clean['history'])
    dump_json(root/'model_readiness.json',readiness)
    if not check.passed.all():raise AssertionError(check.loc[~check.passed].to_dict('records'))
    return {'processed':processed,'features':f,'metadata':meta,'rejected':rejected,'readiness':readiness,'config':cfg,'root':root}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data-dir',required=True);p.add_argument('--output-dir',default='results_private');p.add_argument('--config');a=p.parse_args()
    r=run(a.data_dir,a.output_dir,json.loads(Path(a.config).read_text()) if a.config else None)
    from review import run_review
    run_review(r)
    print(json.dumps(r['readiness'],ensure_ascii=False,indent=2))
