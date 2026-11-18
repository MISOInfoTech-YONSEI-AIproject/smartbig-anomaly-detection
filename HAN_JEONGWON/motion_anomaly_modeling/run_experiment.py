"""Bounded training comparison; fixed shared evaluation, no clinical labels."""
from pathlib import Path
import argparse,json,time,platform,hashlib
import numpy as np,pandas as pd,torch,sklearn,transformers,joblib
from modeling import *

def write_json(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def run(args):
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    private=root/'LOCAL_ONLY';private.mkdir(exist_ok=True);models=private/'models';models.mkdir(exist_ok=True)
    public=root/'results';public.mkdir(exist_ok=True)
    data=Path(args.data);evaluation=Path(args.evaluation)
    torch.set_num_threads(4)
    tx,tm,tids=load_train(data)
    val_ids=np.load(data/'validation_arrays.npz',allow_pickle=False)['window_ids']
    val=load_evaluation(evaluation,'validation',val_ids)
    wx=np.load(data/'validation_arrays.npz',allow_pickle=False)
    vx,vm=canonical(wx['X'][:,:,0],wx['feature_mask'][:,:,0])
    train_meta=pd.read_csv(data/'train_windows.csv');vmeta=pd.read_csv(data/'validation_windows.csv')
    assert train_meta['window_id'].tolist()==tids.tolist()
    assert not(set(train_meta.patient_id)&set(vmeta.patient_id))
    norm=pd.read_csv(data/'normalization_parameters.csv').set_index('변수')
    center,scale=float(norm.loc['motion_index','중심값']),float(norm.loc['motion_index','나눗값'])
    zero=-center/scale
    expected={'train_arrays.npz':'135925dfd742f0669103ed65d5472fecbc0db60f','validation_arrays.npz':'53339f244523f9c448d083d1d8bb6a42a1ad27b9','test_arrays.npz':'6555d6a03256c3ebb870c08fc3a39298a6ee192a'}
    inputs={n:digest(data/n) for n in expected}
    for n,h in expected.items():assert inputs[n]['git_blob_sha']==h
    eval_hashes={f'{s}_evaluation.npz':digest(evaluation/f'{s}_evaluation.npz') for s in ['validation','test']}
    assert eval_hashes['validation_evaluation.npz']['git_blob_sha']=='10800cb83e04033049a1645f54123e5d06a0cf25'
    assert eval_hashes['test_evaluation.npz']['git_blob_sha']=='e2ca6b4f24681a70bd7d0499bb122e0e6b97e09f'
    cfg=dict(source_commit='0b70dc8576543dd391081ec6f0f3cd1b144387b2',task='shared controlled motion transformation detection',common_preprocessing_unchanged=True,input='motion_index + validity mask only; 13-channel source retained unchanged',train_windows=len(tx),validation_windows=len(vx),train_confirmed_normal=False,clinical_labels_used=False,clinical_metrics=None,feature_names=FEATURES,neural_seeds=[17,42,73],epochs=args.epochs,patience=3,neural_epoch_selection='unmodified validation masked reconstruction MSE',model_selection='mean validation primary AP, deterministic tie by model/parameter',threshold='minimize max(reference alert rate, transformed miss rate); tie lower miss then larger threshold',primary_types=['isolated_spike','level_shift'],auxiliary_type='variability_increase',test_scope='development holdout; source test has prior forecasting use',inference='completed 30-step window, not pointwise causal streaming',evaluation_seed=17,inputs=inputs,evaluation_inputs=eval_hashes,versions=dict(python=platform.python_version(),torch=torch.__version__,sklearn=sklearn.__version__,transformers=transformers.__version__,numpy=np.__version__),source_code_sha256={n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest() for n in ['modeling.py','run_experiment.py']})
    write_json(public/'protocol.json',cfg)
    primary=val['meta'].evaluation_role.to_numpy()=='primary'
    plans=[('Rule',0,[17]),('LOF',20,[17]),('LOF',50,[17]),('PCA',.8,[17]),('PCA',.95,[17]),('IsolationForest',128,[17,42,73]),('IsolationForest',256,[17,42,73]),('CNN1D',16,[17,42,73]),('PatchTST',16,[17,42,73])]
    rows=[];hist=[];fitted={};checks=[]
    for kind,param,seeds in plans:
        for seed in seeds:
            key=f'{kind}_{param}_{seed}';start=time.perf_counter()
            if kind in {'CNN1D','PatchTST'}:
                file=models/f'{key}.pt';model,h=train_neural(kind,seed,tx,tm,vx,vm,file,args.epochs);hist.extend(h)
            else:
                model=Statistical(kind,param,seed,zero).fit(tx,tm);file=models/f'{key}.joblib';joblib.dump(model,file)
            score=model.score(val['x'],val['m']);assert np.isfinite(score).all()
            threshold=threshold_balanced(val['y'][primary],score[primary]);r=metrics(val['y'][primary],score[primary],threshold)
            params=sum(p.numel() for p in model.parameters()) if isinstance(model,Neural) else None
            rows.append(dict(model=kind,parameter=param,seed=seed,key=key,seconds=time.perf_counter()-start,parameters=params,**r))
            np.save(private/f'{key}_validation_scores.npy',score)
            restored=load_neural(file) if kind in {'CNN1D','PatchTST'} else joblib.load(file)
            np.testing.assert_allclose(restored.score(val['x'][:8],val['m'][:8]),score[:8],rtol=1e-6,atol=1e-7)
            mutated=val['x'][:8].copy();mutated[~val['m'][:8]]=np.nan
            np.testing.assert_allclose(model.score(mutated,val['m'][:8]),score[:8],rtol=1e-6,atol=1e-7)
            fitted[key]=(file,threshold)
            checks.append(dict(key=key,finite_scores=True,reload_matches=True,invalid_nan_invariant=True))
            print(json.dumps(dict(key=key,AP=round(r['ap'],5),F1=round(r['f1'],5),seconds=round(rows[-1]['seconds'],2))),flush=True)
            pd.DataFrame(rows).to_csv(public/'validation_runs.csv',index=False)
            pd.DataFrame(hist).to_csv(public/'learning_history.csv',index=False)
    runs=pd.DataFrame(rows)
    ranking=runs.groupby(['model','parameter'],as_index=False).agg(ap_mean=('ap','mean'),ap_std=('ap',lambda s:float(np.std(s,ddof=0))),f1_mean=('f1','mean'),reference_alert_rate_mean=('reference_alert_rate','mean'),miss_rate_mean=('miss_rate','mean'),runs=('seed','count'),seconds_total=('seconds','sum')).sort_values(['ap_mean','model','parameter'],ascending=[False,True,True])
    ranking.to_csv(public/'validation_ranking.csv',index=False)
    best=ranking.iloc[0];selection=dict(model=str(best.model),parameter=float(best.parameter),seed=17,selection_split='validation',selection_uses_test=False,validation_ap_mean=float(best.ap_mean),frozen_at_utc=pd.Timestamp.now(tz='UTC').isoformat(),clinical_metrics=None)
    selection['key']=f"{best.model}_{int(best.parameter) if float(best.parameter).is_integer() else best.parameter}_17"
    write_json(public/'selection_frozen.json',selection)
    # Test is scored only after selection and all family configurations are frozen.
    te_ids=np.load(data/'test_arrays.npz',allow_pickle=False)['window_ids'];test=load_evaluation(evaluation,'test',te_ids)
    test_meta=pd.read_csv(data/'test_windows.csv')
    assert not(set(train_meta.patient_id)&set(test_meta.patient_id)) and not(set(vmeta.patient_id)&set(test_meta.patient_id))
    all_rows=[];type_rows=[];pred=[];family=ranking.drop_duplicates('model')
    selected=None
    for _,candidate in family.iterrows():
        param=candidate.parameter;key=f"{candidate.model}_{int(param) if float(param).is_integer() else param}_17"
        file,threshold=fitted[key];kind=candidate.model
        model=load_neural(file) if kind in {'CNN1D','PatchTST'} else joblib.load(file)
        for split,d in [('validation',val),('test',test)]:
            s=np.load(private/f'{key}_validation_scores.npy') if split=='validation' else model.score(d['x'],d['m'])
            use=d['meta'].evaluation_role.to_numpy()=='primary'
            all_rows.append(dict(split=split,model=kind,parameter=param,seed=17,**metrics(d['y'][use],s[use],threshold)))
            for typ in ['isolated_spike','level_shift','variability_increase']:
                keep=d['meta'].paired_transformation_type.to_numpy()==typ
                type_rows.append(dict(split=split,model=kind,transformation=typ,**metrics(d['y'][keep],s[keep],threshold)))
            pd.DataFrame({'pair_id':d['meta'].pair_id,'patient_id':d['meta'].patient_id,'y':d['y'],'score':s,'threshold':threshold,'model':kind,'type':d['meta'].paired_transformation_type}).to_csv(private/f'{kind}_{split}_scores.csv',index=False,float_format='%.17g')
            if key==selection['key'] and split=='test':
                selected=all_rows[-1];pred=s
        # No statistical model files are published: neighbor estimators contain train records.
    pd.DataFrame(all_rows).to_csv(public/'family_metrics.csv',index=False)
    pd.DataFrame(type_rows).to_csv(public/'type_metrics.csv',index=False)
    write_json(public/'selected_test_metrics.json',selected)
    write_json(public/'verification.json',dict(training_runs=len(rows),per_run=checks,shared_evaluation_pairs=dict(validation=324,test=315,validation_primary=285,test_primary=285),train_unmodified=True,paired_masks_equal=True,clinical_metrics=None,source_files_unchanged=all(digest(data/n)==v for n,v in inputs.items()),test_used_for_selection=False))
    write_json(public/'clinical_metrics.json',dict(precision=None,recall=None,f1=None,reason='No confirmed clinical labels; reported metrics concern controlled transformations only'))
    print('DONE',json.dumps(dict(selection=selection,test=selected),ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--evaluation',required=True);p.add_argument('--output',default='run_output');p.add_argument('--epochs',type=int,default=15);run(p.parse_args())
