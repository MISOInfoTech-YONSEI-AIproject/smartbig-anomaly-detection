"""Develop on Validation groups, freeze settings, evaluate uploaded shared Test once."""
from __future__ import annotations
import argparse,json,hashlib,sys,time,platform
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import sklearn
import optuna
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import average_precision_score
from model_core import Detector,feature_frame,EVENT14,RELATIVE,gate,thresholds,metrics,macro_ap,bootstrap_differences

SEEDS=[7,17,37]
SOURCE_COMMIT='be069753bd658ab2f7efee353485b2135b87006b'
EXPECTED_TEST_SHA='6a15f9a3c5b4528d46de299c09dbca62ff6ac3d622c68ecc92da9399773856f3'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def load_npz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def history_table(df):
    answer=pd.DataFrame(index=df.index,columns=['past60_mean','past60_std','past60_count'],dtype=float)
    for _,g in df.groupby(['patient_id','device_id'],sort=False,dropna=True):
        g=g.sort_values('timestamp')
        signal=pd.Series(g.motion_index.where(g.motion_index_mask.eq(1)).to_numpy(float),index=pd.DatetimeIndex(g.timestamp))
        roll=signal.rolling('60min',closed='left',min_periods=1)
        answer.loc[g.index]=np.column_stack([roll.mean(),roll.std(ddof=1),roll.count()])
    answer['past60_count']=answer.past60_count.fillna(0)
    return answer


def load_development(repo,csv):
    r=Path(repo);source=pd.read_csv(csv,low_memory=False)
    source.timestamp=pd.to_datetime(source.timestamp,utc=True)
    if source.row_id.duplicated().any():raise ValueError('Duplicate row IDs')
    raw=source.set_index('row_id')
    train_dir=r/'KIM_JUYEON/anomaly_detection/results/model_input_preparation/latest'
    train=load_npz(train_dir/'train_arrays.npz')
    assert train['feature_names'][0]=='motion_index'
    train_meta=pd.read_csv(train_dir/'train_windows.csv')
    assert np.array_equal(train['window_ids'],train_meta.window_id)
    rows=raw.loc[train['row_ids'].reshape(-1)]
    xt=rows.motion_index.to_numpy(float).reshape(-1,30)
    mt=rows.motion_index_mask.to_numpy().reshape(-1,30)==1
    assert np.array_equal(mt,train['feature_mask'][:,:,0])
    assert rows.split.eq('train').all()
    val_dir=r/'KIM_JUYEON/anomaly_detection/results/evaluation_dataset/latest'
    val=load_npz(val_dir/'validation_evaluation.npz');vm=pd.read_csv(val_dir/'validation_metadata.csv')
    assert np.array_equal(val['sample_ids'],vm.sample_id)
    assert np.array_equal(val['y_experiment'],vm.experiment_label)
    assert not set(train['row_ids'].reshape(-1))&set(val['row_ids'].reshape(-1))
    source['_pos']=np.arange(len(source));pos=source.set_index('row_id')._pos
    hist=history_table(source)
    def gethist(rowids):return hist.loc[pos.loc[rowids[:,0]].to_numpy()].to_numpy(float)
    ht=gethist(train['row_ids']);hv=gethist(val['row_ids'])
    pg=source[['patient_id','split_group_id']].drop_duplicates().set_index('patient_id').split_group_id
    assert pg.index.is_unique
    vm['split_group_id']=vm.patient_id.map(pg)
    assert vm.split_group_id.notna().all()
    primary=vm.evaluation_role.eq('primary').to_numpy();vm=vm.loc[primary].reset_index(drop=True)
    xv=val['X_raw'][primary,:,0].astype(float);mv=val['feature_mask'][primary,:,0];hv=hv[primary]
    for x,m in [(xt,mt),(xv,mv)]:
        assert all(gate(a,b) for a,b in zip(x,m))
        assert np.isfinite(x[m]).all()
    valid=xt[mt];constants=dict(low=float(np.quantile(valid,.25)),high=float(np.quantile(valid,.9)),center=float(valid.mean()),scale=float(valid.std(ddof=0)))
    legacy=json.loads((r/'PARK_HYEEUN/motion_anomaly_project/experiment_results/selected_test/selected_model.json').read_text())
    groups=vm.split_group_id
    splitter=GroupShuffleSplit(n_splits=1,test_size=.4,random_state=20261124)
    search,rest=next(splitter.split(vm,groups=groups))
    confirm_local,cal_local=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=20261125).split(vm.iloc[rest],groups=groups.iloc[rest]))
    confirm,calibrate=rest[confirm_local],rest[cal_local]
    splits={'search':search,'confirmation':confirm,'calibration':calibrate}
    group_sets=[set(groups.iloc[idx]) for idx in splits.values()]
    assert not any(a&b for i,a in enumerate(group_sets) for b in group_sets[i+1:])
    for idx in splits.values():
        sub=vm.iloc[idx];assert sub.groupby('pair_id').size().eq(2).all()
        for typ in ['isolated_spike','level_shift']:assert sub.loc[sub.paired_transformation_type.eq(typ),'experiment_label'].nunique()==2
    return dict(xt=xt,mt=mt,ht=ht,xv=xv,mv=mv,hv=hv,vm=vm,train=train,constants=constants,legacy=legacy,source=source,history=hist,pos=pos,splits=splits,paths=[train_dir/'train_arrays.npz',val_dir/'validation_evaluation.npz',val_dir/'validation_metadata.csv'])


def augmented(data,seed):
    rng=np.random.default_rng(seed);n=len(data['xt']);chosen=rng.choice(n,int(n*.05),replace=False)
    xx=data['xt'][chosen].copy();mm=data['mt'][chosen].copy()
    for i in range(len(chosen)):
        for j in rng.permutation(np.flatnonzero(mm[i])):
            proposed=mm[i].copy();proposed[j]=False
            if gate(xx[i],proposed):mm[i]=proposed;break
    return chosen,xx,mm


def run(repo,csv,test_npz,test_meta,out,trials):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);(out/'models').mkdir(exist_ok=True)
    if (out/'test_metrics.csv').exists():raise RuntimeError('Test already evaluated in this folder; use verify.py rather than tuning and reevaluating.')
    assert sha(test_npz)==EXPECTED_TEST_SHA,'Unexpected Test bytes'
    assert Path(test_meta).read_bytes()==(Path(repo)/'shared_test_dataset/test_metadata.csv').read_bytes()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    print('Loading Train and Validation only...',flush=True)
    data=load_development(repo,csv);c=data['constants'];vm=data['vm'];splits=data['splits'];y=vm.experiment_label.to_numpy()
    ft=feature_frame(data['xt'],data['mt'],data['ht'],**c);fv=feature_frame(data['xv'],data['mv'],data['hv'],**c)
    names={'legacy65':data['legacy']['features'],'event14':EVENT14,'context18':EVENT14+RELATIVE}
    baseline_cfg=dict(features='legacy65',neighbors=20,metric='euclidean',scaler='standard')
    baseline=Detector(baseline_cfg,names['legacy65']).fit(ft);bs=baseline.score(fv)
    frozen_prior=json.loads((Path(repo)/'PARK_HYEEUN/motion_anomaly_project/experiment_results/selected_test/final_summary.json').read_text())
    prior_threshold=frozen_prior['threshold']
    # Reproduce previous model training features where archived local outputs are available.
    baseline_reproduction={'artifact_status':'previous model was not saved; reconstruct identical Train/configuration', 'prior_threshold':prior_threshold}
    archive=Path(csv).parent.parent/'results/validation_baseline/features.csv'
    if archive.exists():
        old=pd.read_csv(archive);old=old.loc[old.split.eq('train'),names['legacy65']].reset_index(drop=True)
        difference=np.nanmax(abs(old.to_numpy()-ft[names['legacy65']].to_numpy()))
        assert difference<1e-10,difference
        baseline_reproduction['max_training_feature_difference']=float(difference)
    split_info={k:dict(samples=len(idx),pairs=int(vm.iloc[idx].pair_id.nunique()),groups=int(vm.iloc[idx].split_group_id.nunique()),types=vm.iloc[idx].paired_transformation_type.value_counts().to_dict()) for k,idx in splits.items()}
    write(out/'protocol.json',dict(source_commit=SOURCE_COMMIT,uploaded_test_sha256=sha(test_npz),uploaded_metadata_sha256=sha(test_meta),source_csv_sha256=sha(csv),
        task='controlled motion perturbation detection, not clinical risk',selection_metric='mean AP for isolated_spike and level_shift on search Validation',
        primary_policy='alarm_05: conservative 5% unmodified calibration-Validation alarm cap',
        test_used_for_tuning=False,test_reuse_caveat='Original Test patients/windows were inspected in previous work; teammate published results also exist. Not a wholly unseen clinical final test.',
        group_split_seed=20261124,split=split_info,constants=c,feature_sets=names,
        augmentation='5% original Train windows copied; hide one observed time point while preserving >=24 and longest missing <=2; duplicate control; original Train preprocessing frozen; if no valid masking location exists, keep copy unchanged and report count',
        dependencies=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,optuna=optuna.__version__),
        data_manifest=[dict(path=str(p.relative_to(repo)),sha256=sha(p)) for p in data['paths']],baseline_reproduction=baseline_reproduction))
    # Fixed features are computed without sample/group/label/type metadata.
    cache={};records=[];best_by_seed=[]
    def evaluate_config(config):
        key=json.dumps(config,sort_keys=True)
        if key not in cache:
            model=Detector(config,names[config['features']]).fit(ft)
            s=model.score(fv);cache[key]=(macro_ap(vm.iloc[splits['search']],s[splits['search']]),s)
        return cache[key]
    print('Optuna search: three sampler seeds...',flush=True)
    for seed in SEEDS:
        study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=seed))
        study.enqueue_trial(baseline_cfg)
        def objective(t):
            config=dict(features=t.suggest_categorical('features',list(names)),neighbors=t.suggest_int('neighbors',10,150,step=5),metric=t.suggest_categorical('metric',['euclidean','manhattan']),scaler=t.suggest_categorical('scaler',['standard','robust']))
            value,_=evaluate_config(config);return value
        study.optimize(objective,n_trials=trials)
        for t in study.trials:records.append(dict(sampler_seed=seed,trial=t.number,search_macro_ap=t.value,**t.params))
        best_by_seed.append(dict(seed=seed,search_macro_ap=study.best_value,**study.best_params))
        print('Search seed',seed,'best',study.best_value,study.best_params,flush=True)
    pd.DataFrame(records).to_csv(out/'optuna_trials.csv',index=False)
    pd.DataFrame(best_by_seed).to_csv(out/'search_seed_results.csv',index=False)
    # Select on search only; confirmation is a predeclared accept/reject gate, not a second search.
    best=max(cache,key=lambda k:cache[k][0]);candidate_cfg=json.loads(best);candidate_score=cache[best][1]
    candidate=Detector(candidate_cfg,names[candidate_cfg['features']]).fit(ft)
    selection=dict(candidate=candidate_cfg,search_macro_ap=cache[best][0],seed_runs=best_by_seed)
    # Duplicate and missingness augmentation experiment, same original preprocessing.
    aug_records=[];aug_frames={}
    for seed in SEEDS:
        idx,xx,mm=augmented(data,seed)
        dup=ft.iloc[idx].copy();aug=feature_frame(xx,mm,data['ht'][idx],**c)
        for method,extra in [('duplicate',dup),('masked_one',aug)]:
            model=Detector(candidate_cfg,names[candidate_cfg['features']]).fit(ft,extra)
            s=model.score(fv)
            aug_records.append(dict(seed=seed,method=method,added_windows=len(idx),actual_hidden_points=int((data['mt'][idx]!=mm).sum()) if method=='masked_one' else 0,unchanged_copies=int(((data['mt'][idx]!=mm).sum(axis=1)==0).sum()) if method=='masked_one' else len(idx),search_macro_ap=macro_ap(vm.iloc[splits['search']],s[splits['search']])))
            aug_frames[(method,seed)]=extra
    augmentation=pd.DataFrame(aug_records);augmentation.to_csv(out/'augmentation.csv',index=False)
    noaug_value=cache[best][0]
    # Conservative adoption requires every augmentation seed to improve >0.005 and beat duplicate.
    masked=augmentation[augmentation.method.eq('masked_one')].set_index('seed')
    dup=augmentation[augmentation.method.eq('duplicate')].set_index('seed')
    adopt=bool((masked.search_macro_ap>noaug_value+.005).all() and (masked.search_macro_ap>dup.search_macro_ap).all())
    augmentation_choice='masked_one' if adopt else 'none'
    extra=aug_frames[('masked_one',SEEDS[0])] if adopt else None
    candidate=Detector(candidate_cfg,names[candidate_cfg['features']]).fit(ft,extra);candidate_score=candidate.score(fv)
    conf=splits['confirmation'];conf_base=macro_ap(vm.iloc[conf],bs[conf]);conf_new=macro_ap(vm.iloc[conf],candidate_score[conf])
    accept=conf_new>conf_base
    final_cfg=candidate_cfg if accept else baseline_cfg
    final=candidate if accept else baseline
    fs=candidate_score if accept else bs
    cal=splits['calibration'];base_thresholds=thresholds(y[cal],bs[cal]);final_thresholds=thresholds(y[cal],fs[cal])
    confirmation_ci=bootstrap_differences(vm.iloc[conf].reset_index(drop=True),bs[conf],candidate_score[conf],base_thresholds['alarm_05'],thresholds(y[cal],candidate_score[cal])['alarm_05'],repeats=1000)
    write(out/'confirmation_intervals.json',confirmation_ci)
    selection.update(confirmation_macro_ap_baseline=conf_base,confirmation_macro_ap_candidate=conf_new,accepted=accept,
        augmentation_selected=augmentation_choice if accept else 'none',augmentation_adoption_rule='all 3 masking seeds exceed no-augmentation AP by >0.005 and beat same-seed duplicate',
        final_config=final_cfg,baseline_thresholds=base_thresholds,final_thresholds=final_thresholds,legacy_threshold=prior_threshold,
        feature_count=len(final.names),freeze_before_test=True)
    write(out/'selection_frozen.json',selection)
    # LOF has no RNG; inspect identical fit and Train-subset uncertainty separately.
    same=[];sub=[];rng_base=np.arange(len(ft))
    for seed in SEEDS:
        m=Detector(final_cfg,final.names).fit(ft,extra if accept else None)
        same.append(dict(seed_label=seed,max_score_difference=float(np.max(abs(m.score(fv)-fs))),explanation='LOF has no random_state; identical input order/config'))
        rng=np.random.default_rng(seed);keep=np.sort(rng.choice(rng_base,int(len(ft)*.9),replace=False))
        m=Detector(final_cfg,final.names).fit(ft.iloc[keep])
        s=m.score(fv);top_a=set(np.argsort(fs)[-max(1,int(.05*len(fs))):]);top_b=set(np.argsort(s)[-max(1,int(.05*len(s))):])
        sub.append(dict(seed=seed,train_windows=len(keep),confirmation_macro_ap=macro_ap(vm.iloc[conf],s[conf]),top5_jaccard=len(top_a&top_b)/len(top_a|top_b)))
    pd.DataFrame(same).to_csv(out/'deterministic_seed_checks.csv',index=False);pd.DataFrame(sub).to_csv(out/'train_subsample_checks.csv',index=False)
    bundles={
        'historical':dict(model=baseline,thresholds={'historical_q95':prior_threshold},constants=c,protocol='legacy65_k20_standard_euclidean'),
        'baseline_calibrated':dict(model=baseline,thresholds=base_thresholds,constants=c,protocol='same legacy model; new calibration policies'),
        'improved':dict(model=final,thresholds=final_thresholds,constants=c,protocol='search-selected and confirmation-gated')}
    for name,bundle in bundles.items():joblib.dump(bundle,out/'models'/f'{name}.joblib',compress=3)
    # Development metrics, before accessing any Test label/score.
    val_rows=[]
    for subset,idx in splits.items():
        for name,b in bundles.items():
            scores=bs if name!='improved' else fs
            for policy,t in b['thresholds'].items():
                val_rows.append(dict(split=subset,model=name,policy=policy,macro_ap=macro_ap(vm.iloc[idx],scores[idx]),**metrics(y[idx],scores[idx],t)))
    pd.DataFrame(val_rows).to_csv(out/'validation_metrics.csv',index=False)
    evaluate_frozen_test(repo,csv,test_npz,test_meta,out)


def evaluate_frozen_test(repo,csv,test_npz,test_meta,out):
    out=Path(out)
    if (out/'test_metrics.csv').exists():raise RuntimeError('Use verify.py to reapply existing scores; Test result already recorded.')
    assert sha(test_npz)==EXPECTED_TEST_SHA
    data=load_development(repo,csv);c=data['constants'];vm=data['vm']
    bundles={name:joblib.load(out/'models'/f'{name}.joblib') for name in ['historical','baseline_calibrated','improved']}
    base_thresholds=bundles['baseline_calibrated']['thresholds'];final_thresholds=bundles['improved']['thresholds']
    same=pd.read_csv(out/'deterministic_seed_checks.csv').to_dict('records')
    print('Configuration and thresholds frozen. Evaluating uploaded Test now.',flush=True)
    test=load_npz(test_npz);tm=pd.read_csv(test_meta,float_precision='round_trip')
    assert test['feature_names'][0]=='motion_index' and test['X_raw'].shape[1:]==(30,4)
    assert np.array_equal(test['sample_ids'],tm.sample_id)
    assert np.array_equal(test['pair_ids'],tm.pair_id)
    assert np.array_equal(test['y_experiment'],tm.experiment_label)
    assert not set(test['row_ids'].reshape(-1))&set(data['train']['row_ids'].reshape(-1))
    assert not set(tm.split_group_id)&set(vm.split_group_id)
    assert tm.groupby('pair_id').size().eq(2).all()
    xx=test['X_raw'][:,:,0].astype(float);mm=test['feature_mask'][:,:,0]
    assert all(gate(x,m) for x,m in zip(xx,mm))
    ht=tm[['past60_mean','past60_std','past60_count']].to_numpy(float)
    # Independently verify supplied pre-window context from the original source; no future rows used.
    expected=data['history'].loc[data['pos'].loc[test['row_ids'][:,0]].to_numpy()].to_numpy(float)
    # Missing history count is NaN in the supplied metadata, zero in the source audit.
    ht[:,2]=np.nan_to_num(ht[:,2],nan=0.)
    assert np.allclose(ht,expected,equal_nan=True,rtol=1e-10,atol=1e-12)
    ff=feature_frame(xx,mm,ht,**c);ys=test['y_experiment'];scores={};test_rows=[]
    for name,b in bundles.items():
        scores[name]=b['model'].score(ff)
        for policy,t in b['thresholds'].items():
            for role,flag in [('primary',tm.evaluation_role.eq('primary').to_numpy()),('auxiliary',tm.evaluation_role.eq('auxiliary').to_numpy()),
                ('isolated_spike',tm.paired_transformation_type.eq('isolated_spike').to_numpy()),('level_shift',tm.paired_transformation_type.eq('level_shift').to_numpy())]:
                test_rows.append(dict(model=name,policy=policy,scope=role,**metrics(ys[flag],scores[name][flag],t)))
    pd.DataFrame(test_rows).to_csv(out/'test_metrics.csv',index=False)
    primary=tm.evaluation_role.eq('primary').to_numpy();pm=tm.loc[primary].reset_index(drop=True)
    ci=bootstrap_differences(pm,scores['baseline_calibrated'][primary],scores['improved'][primary],base_thresholds['alarm_05'],final_thresholds['alarm_05'])
    write(out/'test_paired_intervals.json',ci)
    # Round-trip predictions and explicit NPZ ordering integrity.
    check=[]
    for name,b in bundles.items():
        reloaded=joblib.load(out/'models'/f'{name}.joblib');s=reloaded['model'].score(ff)
        assert np.array_equal(s,scores[name]);check.append(dict(model=name,round_trip_exact=True,sha256=sha(out/'models'/f'{name}.joblib')))
    write(out/'verification.json',dict(array_shape=list(test['X_raw'].shape),primary_samples=int(primary.sum()),
        primary_original=int((ys[primary]==0).sum()),primary_transformed=int((ys[primary]==1).sum()),primary_groups=int(pm.split_group_id.nunique()),
        sample_pair_label_order_checked=True,train_test_rows_disjoint=True,validation_test_groups_disjoint=True,
        all_test_quality_gates_pass=True,context_matches_strictly_prior_source=True,round_trip=check,
        seed_deterministic_max_difference=max(r['max_score_difference'] for r in same),test_sha256=sha(test_npz)))
    # Per-sample scores retained locally, excluded from GitHub deliverables.
    private=out.parent/'private_scores';private.mkdir(exist_ok=True)
    pd.DataFrame({'sample_id':tm.sample_id,**scores}).to_csv(private/'test_scores.csv',index=False)
    print('DONE: frozen model evaluation complete.',flush=True)
    print(pd.DataFrame(test_rows).query("scope=='primary' and (policy=='alarm_05' or policy=='historical_q95' or policy=='balanced')").to_string(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repository',required=True);p.add_argument('--source-csv',required=True)
    p.add_argument('--test-npz',required=True);p.add_argument('--test-metadata',required=True);p.add_argument('--out',required=True);p.add_argument('--trials-per-seed',type=int,default=30);p.add_argument('--evaluate-frozen-only',action='store_true')
    a=p.parse_args()
    if a.evaluate_frozen_only:evaluate_frozen_test(a.repository,a.source_csv,a.test_npz,a.test_metadata,a.out)
    else:run(a.repository,a.source_csv,a.test_npz,a.test_metadata,a.out,a.trials_per_seed)
