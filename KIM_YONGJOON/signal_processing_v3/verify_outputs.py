"""Read saved outputs and independently check raw preservation and tensor traces."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from load_inputs import input_smoke_check

def verify(root):
    root=Path(root);checks=[]
    def check(name,passed,detail=''):checks.append({'check':name,'passed':bool(passed),'detail':str(detail)})
    for name,cols in [('motion',['움직임지수']),('gateway',['c05','c06','c08'])]:
        orig=pd.read_csv(root/f'normalized/{name}.csv.gz',dtype={'_row_id':str})
        aligned=pd.read_csv(root/f'aligned/{name}_1min.csv.gz',dtype={'_row_id':str})
        kept=aligned.loc[aligned.record_present & ~aligned.conflict]
        merge=kept[['_row_id']+cols].merge(orig[['_row_id']+cols],on='_row_id',suffixes=('_kept','_source'),validate='one_to_one')
        check(name+'_source_rows_traceable',len(merge)==len(kept))
        for col in cols:
            a=merge[col+'_kept'].to_numpy(float);b=merge[col+'_source'].to_numpy(float)
            check(name+'_'+col+'_raw_unchanged',np.allclose(a,b,rtol=0,atol=0,equal_nan=True))
            check(name+'_'+col+'_observed_zeros_preserved',np.array_equal(a==0,b==0))
        # Independently recompute unanimous values from all original candidates,
        # including missing-vs-present conflicts. Never trust only saved flags.
        keys=['환자번호'] if name=='motion' else ['c02','c03']
        time='측정일시' if name=='motion' else 'c04'
        seq='NO' if name=='motion' else 'c01'
        payload=[c for c in orig if not c.startswith('_') and c!=seq]
        orig['_bin']=pd.to_datetime(orig[time]).dt.ceil('60s')
        aligned['_bin']=pd.to_datetime(aligned.time)
        groups=orig.groupby(keys+['_bin'],dropna=False)
        a=aligned.loc[aligned.record_present].set_index(keys+['_bin'])
        timing=groups[time].nunique(dropna=False).reindex(a.index).gt(1)
        policy=json.loads((root/'config_used.json').read_text()).get('duplicate_policy','row_mask')
        for col in [c for c in payload if c not in keys+[time]]:
            count=groups[col].nunique(dropna=False).reindex(a.index)
            expected_mask=a.conflict if name=='gateway' or policy=='row_mask' else count.gt(1)|timing
            check(name+'_'+col+'_mask_policy',np.array_equal(a['masked__'+col],expected_mask))
            check(name+'_'+col+'_disagreement_flag',np.array_equal(a['conflict__'+col],count.gt(1)))
            check(name+'_'+col+'_ambiguous_values_absent',a.loc[expected_mask,col].isna().all())
            # min_count=1 retains missingness for unanimous-missing fields;
            # comparison below only inspects unanimous nonmissing values.
            consensus=groups[col].first().reindex(a.index)
            expected=consensus.mask(expected_mask)
            equal=(a[col].astype('string').fillna('<NA>')==expected.astype('string').fillna('<NA>')).all()
            check(name+'_'+col+'_consensus_preserved',equal)
        valid=orig[keys+[time]].notna().all(axis=1)
        check(name+'_all_valid_source_rows_in_provenance',len(pd.read_csv(root/f'audit/{name}_row_provenance.csv.gz'))==int(valid.sum()))
        excluded=pd.read_csv(root/f'audit/{name}_alignment_excluded.csv.gz')
        check(name+'_excluded_rows_accounted',set(excluded._row_id)==set(orig.loc[~valid,'_row_id']))
    m=pd.read_csv(root/'signals/motion_signals.csv.gz');m['time']=pd.to_datetime(m.time)
    meta=pd.read_csv(root/'model_input/window_metadata.csv.gz');meta['start']=pd.to_datetime(meta.start);meta['end']=pd.to_datetime(meta.end)
    scaler=json.loads((root/'model_input/scaler.json').read_text())
    train=m.loc[m.split.eq('train'),'움직임지수'];center=float(train.median());scale=float(train.quantile(.75)-train.quantile(.25)) or 1.
    check('saved_scaler_train_median',np.isclose(center,scaler['center']['motion_raw']))
    check('saved_scaler_train_iqr',np.isclose(scale,scaler['scale']['motion_raw']))
    indexed=m.set_index(['stream_id','time'])
    for split in ['train','validation','test']:
        a=np.load(root/f'model_input/{split}.npz',allow_pickle=False);X=a['X'];M=a['feature_mask'];T=a['time_mask'];raw_ix=list(a['feature_names']).index('motion_raw')
        trace_ok=mask_ok=padding_ok=split_ok=True
        for row in meta.loc[meta.split.eq(split)].itertuples(index=False):
            i=row.array_index;n=row.real_samples;times=pd.date_range(row.start,row.end,freq='min')
            sample=indexed.loc[pd.MultiIndex.from_product([[row.stream_id],times])]
            raw=sample['움직임지수'].to_numpy(float);observed=np.isfinite(raw)
            trace_ok &= len(raw)==n and np.allclose(X[i,:n,raw_ix][observed]*scale+center,raw[observed],rtol=1e-5,atol=1e-6)
            mask_ok &= np.array_equal(M[i,:n,raw_ix],observed)
            padding_ok &= T[i,:n].all() and not T[i,n:].any() and (X[i,n:]==0).all() and not M[i,n:].any()
            split_ok &= sample.split.eq(split).all()
        check(split+'_raw_reconstruction_from_tensor',trace_ok)
        check(split+'_raw_missing_mask_matches_source',mask_ok)
        check(split+'_right_padding_matches_metadata',padding_ok)
        check(split+'_all_steps_in_correct_split',split_ok)
        check(split+'_model_input_smoke',input_smoke_check(root/f'model_input/{split}.npz')['finite'])
    for col in ['움직임지수__ma3','움직임지수__ma3_observed_run']:
        residual='움직임지수__residual_ma3' if col.endswith('__ma3') else 'motion_residual_observed_run'
        ok=m[col].notna() & m[residual].notna()
        check(col+'_plus_residual_restores_original',np.allclose(m.loc[ok,col]+m.loc[ok,residual],m.loc[ok,'움직임지수'],atol=1e-12))
    dates=pd.read_csv(root/'audit/measurement_date_decisions.csv.gz')
    cfg=json.loads((root/'config_used.json').read_text())
    for table in ['motion','gateway']:
        d=dates.loc[dates.table.eq(table)]
        parsed=pd.to_datetime(d.parsed_date)
        orig=pd.read_csv(root/f'normalized/{table}.csv.gz',usecols=['_row_id'])
        check(table+'_date_rows_accounted',set(d.row_id)==set(orig._row_id) and len(d)==len(orig))
        check(table+'_accepted_dates_in_sample_month',parsed.dropna().dt.strftime('%Y-%m').eq(cfg['measurement_period']).all())
        signals=pd.read_csv(root/f'signals/{table}_signals.csv.gz')
        for col in (['움직임지수'] if table=='motion' else ['c05','c06','c08']):
            status=signals[col+'__ma3_status'];support=signals[col+'__ma3_support_count']
            check(table+'_'+col+'_startup_ready_matches_output',np.array_equal(status.eq('ready_3_or_more'),signals[col+'__ma3'].notna()))
            check(table+'_'+col+'_startup_count_matches_status',np.array_equal(status.eq('warmup_under_3'),support.between(1,2)))
    lengths=pd.read_csv(root/'summary/window_length_comparison.csv')
    chosen=lengths.loc[lengths.length_samples.eq(cfg['window_samples'])].set_index('split')
    for split in ['train','validation','test']:
        check(split+'_length_comparison_reproduces_export',int(chosen.loc[split,'accepted_windows'])==int(meta.split.eq(split).sum()))
    selected=json.loads((root/'summary/window_length_decision.json').read_text())
    recommendation=int(lengths.loc[lengths.split.eq('train')].sort_values(['retained_observations','length_samples'],ascending=[False,True]).iloc[0].length_samples)
    check('length_recommendation_training_only',selected['recommended_samples']==recommendation)
    labels=pd.read_csv(root/'audit/label_readiness.csv.gz')
    check('no_automatic_label_approval',not labels.approved_for_training.any())
    check('label_candidates_satisfy_all_gates',np.array_equal(labels.review_candidate,labels.interval_valid & labels.confirmed_manager & labels.binary_value_known & labels.has_observed_point_in_interval))
    out=pd.DataFrame(checks);out.to_csv(root/'summary/independent_validation.csv',index=False)
    if not out.passed.all():raise AssertionError(out.loc[~out.passed].to_dict('records'))
    return {'checks':len(out),'passed':int(out.passed.sum())}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');a=p.parse_args();print(json.dumps(verify(a.root)))
