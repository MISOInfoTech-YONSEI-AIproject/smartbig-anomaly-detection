"""Local zero-shot evaluation of pinned official Chronos-2 Small weights."""
from pathlib import Path
import json,time,inspect
import numpy as np
import torch
from chronos import Chronos2Pipeline
from paths import OUT,ROOT,SOURCE
torch.set_num_threads(2)
torch.manual_seed(7)
import os
model_dir=os.environ.get('CHRONOS_MODEL_DIR','autogluon/chronos-2-small')
pipeline=Chronos2Pipeline.from_pretrained(str(model_dir),revision='ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a',device_map='cpu',torch_dtype=torch.float32)
def inputs(raw,features):
    return [{'target':row[:,0].copy(),'past_covariates':{str(f):row[:,i].copy() for i,f in enumerate(features) if i>0}} for row in raw]
def predict(items):
    with torch.no_grad():
        p=pipeline.predict(items,prediction_length=1,context_length=30,batch_size=256,cross_learning=False)
    assert len(p)==len(items) and all(tuple(x.shape)==(1,len(pipeline.quantiles),1) for x in p)
    return np.array([float(x[0,pipeline.quantiles.index(0.5),0]) for x in p])
report={'model':'autogluon/chronos-2-small','revision':'ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a',
        'mode':'zero-shot; no fine-tuning','context_length':30,'prediction_length':1,'past_covariates':12,
        'future_covariates':0,'cross_learning':False,'missing_values':'NaN; externally standardized inputs inverted before inference',
        'point_forecast':'0.5 quantile (median); official predict_quantiles also calls this mean',
        'parameters':sum(p.numel() for p in pipeline.model.parameters()),'metrics':{},'seconds':{},'checks':{}}
for split in ['validation','test']:
    d=np.load(OUT/'data'/f'{split}_forecast.npz');items=inputs(d['raw_X'],d['feature_names']);pred=[];start=time.perf_counter()
    for i in range(0,len(items),128):
        pred.extend(predict(items[i:i+128]));print(split,min(i+128,len(items)),len(items),flush=True)
    pred=np.asarray(pred);assert np.isfinite(pred).all();y=d['raw_y']
    report['metrics'][split]={'rmse':float(np.sqrt(np.mean((pred-y)**2))),'mae':float(np.abs(pred-y).mean()),'n':len(y)}
    report['seconds'][split]=time.perf_counter()-start
    (OUT/'predictions').mkdir(exist_ok=True);np.save(OUT/'predictions'/f'chronos2small_{split}.npy',pred)
    if split=='validation':
        solo=predict(items[:1]);paired=predict(items[:2])
        assert np.allclose(solo[0],paired[0],rtol=1e-5,atol=1e-6)
        report['checks']['no_cross_patient_batch_influence']=True
        start=time.perf_counter()
        for _ in range(5):predict(items[:1])
        report['cpu_single_window_ms']=(time.perf_counter()-start)/5*1000
        # Record the frozen zero-shot validation result before evaluating test.
        (OUT/'chronos_validation.json').write_text(json.dumps(report,indent=2))
report['checks']['finite_predictions']=True
(OUT/'chronos_benchmark.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print('CHRONOS_EVALUATION_COMPLETE',flush=True)
