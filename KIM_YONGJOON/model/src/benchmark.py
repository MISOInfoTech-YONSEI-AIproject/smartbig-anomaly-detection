from pathlib import Path
import copy,json,random,time,platform
import numpy as np,pandas as pd,torch,transformers
from sklearn.linear_model import Ridge
from hf_models import create,forward,load
from paths import OUT,ROOT,SOURCE
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
def metrics(y,p):return {'rmse':float(np.sqrt(np.mean((y-p)**2))),'mae':float(np.mean(np.abs(y-p))),'n':len(y)}
def seed(n):random.seed(n);np.random.seed(n);torch.manual_seed(n)
def batch_predict(model,name,d):
    model.eval();pred=[]
    with torch.no_grad():
        for start in range(0,len(d['X']),128):
            pred.append(forward(model,name,torch.from_numpy(d['X'][start:start+128]),torch.from_numpy(d['feature_mask'][start:start+128])).numpy())
    return np.concatenate(pred)
def main():
    data={s:dict(np.load(OUT/'data'/f'{s}_forecast.npz',allow_pickle=False)) for s in ['train','validation','test']}
    norm=json.loads((OUT/'normalization_config.json').read_text())['parameters'][0]
    center=norm['center'];scale=norm['scale']
    report={'protocol':json.loads((OUT/'data_audit.json').read_text()),'environment':{'python':platform.python_version(),'torch':torch.__version__,'transformers':transformers.__version__},'baselines':{},'neural_runs':[],'checks':{}}
    (OUT/'models').mkdir(exist_ok=True);(OUT/'predictions').mkdir(exist_ok=True)
    def record(name,predictions):
        report['baselines'][name]={s:metrics(data[s]['raw_y'],p) for s,p in predictions.items()}
        for s,p in predictions.items():np.save(OUT/'predictions'/f'{name}_{s}.npy',p)
    for name in ['train_mean','train_median','last_observed','context_mean','context_median','recent_three_mean']:
        pred={}
        for s,d in data.items():
            raw=d['raw_X'][:,:,0];valid=d['feature_mask'][:,:,0]
            if name=='train_mean':p=np.full(len(raw),data['train']['raw_y'].mean())
            elif name=='train_median':p=np.full(len(raw),np.median(data['train']['raw_y']))
            elif name=='context_mean':p=np.nanmean(raw,axis=1)
            elif name=='context_median':p=np.nanmedian(raw,axis=1)
            elif name=='last_observed':p=np.array([r[m][-1] for r,m in zip(raw,valid)])
            else:p=np.array([r[m][-3:].mean() for r,m in zip(raw,valid)])
            pred[s]=p
        record(name,pred)
    ridge_x={s:np.concatenate([d['X'],d['feature_mask'].astype(np.float32)],axis=-1).reshape(len(d['X']),-1) for s,d in data.items()}
    ridge_trials=[];best=None
    for alpha in [1.,10.,100.,1000.]:
        model=Ridge(alpha=alpha).fit(ridge_x['train'],data['train']['y'])
        p=model.predict(ridge_x['validation'])*scale+center
        val=metrics(data['validation']['raw_y'],p)
        ridge_trials.append({'alpha':alpha,**val})
        if best is None or val['rmse']<best[0]:best=(val['rmse'],model,alpha)
    ridge=best[1];record('ridge',{s:ridge.predict(x)*scale+center for s,x in ridge_x.items()})
    report['ridge_validation_trials']=ridge_trials;report['ridge_alpha']=best[2]
    np.savez_compressed(OUT/'models/ridge.npz',coef=ridge.coef_,intercept=ridge.intercept_,alpha=best[2])
    protocol=report['protocol'];tr=data['train'];va=data['validation']
    tensors=[torch.from_numpy(tr[k]) for k in ['X','feature_mask','y']]
    for name in ['patchtsmixer','patchtst']:
        for random_seed in protocol['seeds']:
            seed(random_seed);model=create(name);optimizer=torch.optim.AdamW(model.parameters(),lr=protocol['learning_rate'],weight_decay=0.001)
            best_score=float('inf');best_state=None;bad=0;history=[];start=time.perf_counter()
            generator=torch.Generator().manual_seed(random_seed)
            for epoch in range(protocol['max_epochs']):
                model.train();order=torch.randperm(len(tr['X']),generator=generator);total=0.
                for ids in order.split(protocol['batch_size']):
                    optimizer.zero_grad();p=forward(model,name,tensors[0][ids],tensors[1][ids]);loss=torch.mean((p-tensors[2][ids])**2)
                    if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step();total+=float(loss.detach())*len(ids)
                vp=batch_predict(model,name,va)*scale+center;v=metrics(va['raw_y'],vp)
                history.append({'epoch':epoch+1,'train_normalized_mse':total/len(tr['X']),'validation':v})
                print(name,random_seed,epoch+1,round(v['rmse'],6),flush=True)
                if v['rmse']<best_score-1e-6:
                    best_score=v['rmse'];best_state=copy.deepcopy(model.state_dict());best_epoch=epoch+1;bad=0
                else:bad+=1
                if bad>=protocol['early_stopping_patience']:break
            seconds=time.perf_counter()-start;model.load_state_dict(best_state);model.eval()
            path=OUT/'models'/f'{name}_seed{random_seed}';model.save_pretrained(path,safe_serialization=True)
            results={}
            for s in ['train','validation']:
                p=batch_predict(model,name,data[s])*scale+center
                np.save(OUT/'predictions'/f'{name}_seed{random_seed}_{s}.npy',p)
                results[s]=metrics(data[s]['raw_y'],p)
            x=torch.from_numpy(va['X'][:4]);m=torch.from_numpy(va['feature_mask'][:4])
            with torch.no_grad():
                a=forward(model,name,x,m)
                altered=torch.where(m,x,torch.full_like(x,123456.))
                b=forward(model,name,altered,m)
                reloaded=load(name,path).eval();c=forward(reloaded,name,x,m)
                assert torch.equal(a,b),'Missing placeholders influenced prediction'
                assert torch.allclose(a,c,atol=1e-7,rtol=1e-7),'Reload differs'
                forward(model,name,x[:1],m[:1]);t=time.perf_counter()
                for _ in range(30):forward(model,name,x[:1],m[:1])
                latency=(time.perf_counter()-t)/30*1000
            run={'model':name,'seed':random_seed,'parameters':sum(p.numel() for p in model.parameters()),'training_seconds':seconds,
                 'best_epoch':best_epoch,'epochs_run':len(history),'cpu_single_window_ms':latency,'metrics':results,'history':history,
                 'placeholder_invariance':True,'save_reload_match':True,'checkpoint':str(path.relative_to(OUT))}
            report['neural_runs'].append(run)
            (OUT/'benchmark.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    for name in ['patchtsmixer','patchtst']:
        runs=[r for r in report['neural_runs'] if r['model']==name]
        best=min(runs,key=lambda r:r['metrics']['validation']['rmse'])
        report.setdefault('model_validation_selection',{})[name]={'seed':best['seed'],'checkpoint':best['checkpoint'],
            'mean_validation_rmse':float(np.mean([r['metrics']['validation']['rmse'] for r in runs]))}
    report['selected_hf_architecture_by_validation']=min(report['model_validation_selection'],key=lambda n:report['model_validation_selection'][n]['mean_validation_rmse'])
    # Lock the two-model/seed decision before computing held-out neural metrics.
    (OUT/'validation_selection.json').write_text(json.dumps(report['model_validation_selection'],indent=2))
    for run in report['neural_runs']:
        model=load(run['model'],OUT/run['checkpoint']).eval()
        p=batch_predict(model,run['model'],data['test'])*scale+center
        np.save(OUT/'predictions'/f'{run["model"]}_seed{run["seed"]}_test.npy',p)
        run['metrics']['test']=metrics(data['test']['raw_y'],p)
    report['all_complete']=True
    (OUT/'benchmark.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print('BENCHMARK_COMPLETE',flush=True)
if __name__=='__main__':main()
