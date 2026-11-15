"""Public estimators and explicit mask adapters for movement anomaly detection."""
from pathlib import Path
import ast
import json
import time

import joblib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parent
CORE_FEATURES = ["mean", "std", "max", "iqr", "adjacent_abs_mean", "adjacent_abs_max"]


def core_features(x, mask, motion_scaler):
    if x.shape != mask.shape or x.ndim != 3 or x.shape[1:] != (30,13):
        raise ValueError("Expected matching (N,30,13) values and masks")
    if not np.isfinite(x[mask]).all():
        raise ValueError("Observed values must be finite")
    center, scale = motion_scaler
    rows = []
    for a, m in zip(x[:,:,0],mask[:,:,0]):
        valid = a[m].astype(float)*scale+center
        if len(valid) < 24:
            raise ValueError("Insufficient observed motion")
        safe = np.where(m,a,0).astype(float)*scale+center
        pairs=m[1:]&m[:-1]
        change=np.abs(np.diff(safe))[pairs]
        if not len(change):
            raise ValueError("No observed adjacent motion pairs")
        q=np.quantile(valid,[.25,.75])
        rows.append([valid.mean(),valid.std(ddof=0),valid.max(),q[1]-q[0],change.mean(),change.max()])
    return np.asarray(rows)


def fit_classical(name, setting, seed, x, mask, scaler):
    if name == "lof":
        model=LocalOutlierFactor(n_neighbors=int(setting),novelty=True,n_jobs=1)
    elif name == "isolation_forest":
        model=IsolationForest(n_estimators=300,max_samples=int(setting),random_state=seed,n_jobs=1)
    elif name == "pca":
        model=PCA(n_components=float(setting),svd_solver="full")
    else:
        raise ValueError(name)
    transform=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),RobustScaler())
    features=transform.fit_transform(core_features(x,mask,scaler))
    model.fit(features)
    return {"name":name,"estimator":model,"transform":transform,"motion_scaler":scaler}


def classical_scores(bundle,x,mask):
    f=bundle["transform"].transform(core_features(x,mask,bundle["motion_scaler"]))
    model=bundle["estimator"]
    if bundle["name"] == "pca":
        return np.square(f-model.inverse_transform(model.transform(f))).mean(1)
    return -model.score_samples(f)


def masked_mse(prediction,target,valid):
    difference=torch.where(valid,prediction-target,torch.zeros_like(prediction))
    return difference.square().sum()/valid.sum().clamp_min(1)


def hidden_inputs(values,valid,blocks):
    hidden_steps=blocks.repeat_interleave(5,dim=1)
    hide=hidden_steps[:,:,None].expand_as(valid).clone()
    for lag in [1,2]:
        hide[:,lag:,1:3] |= hidden_steps[:,:-lag,None]
    hide[:,1:,3] |= hidden_steps[:,:-1]
    visible=valid&~hide
    return {"X":torch.where(visible,values,torch.zeros_like(values)),
            "missing_mask":visible.to(values.dtype)}, valid&hidden_steps[:,:,None]


def make_saits(width):
    from pypots.imputation import SAITS
    from pypots.nn.modules.loss import MSE
    return SAITS(n_steps=30,n_features=13,n_layers=1,d_model=width,n_heads=4,
                 d_k=width//4,d_v=width//4,d_ffn=width*2,dropout=.1,attn_dropout=.1,
                 ORT_weight=0.,MIT_weight=1.,training_loss=MSE,validation_metric=MSE,
                 epochs=20,patience=5,batch_size=128,num_workers=0,device="cpu",
                 saving_path=None,verbose=False).model


def saits_scores(model,x,mask,batch_size=128):
    model.eval(); scores=[]
    with torch.no_grad():
        for start in range(0,len(x),batch_size):
            values=torch.as_tensor(x[start:start+batch_size],dtype=torch.float32)
            valid=torch.as_tensor(mask[start:start+batch_size],dtype=torch.bool)
            numerator=torch.zeros(len(values));denominator=torch.zeros(len(values))
            for block in range(6):
                blocks=torch.zeros((len(values),6),dtype=torch.bool);blocks[:,block]=True
                inputs,target=hidden_inputs(values,valid,blocks)
                prediction=model(inputs)["reconstruction"]
                error=torch.where(target[:,:,0],prediction[:,:,0]-values[:,:,0],0).square()
                numerator+=error.sum(1);denominator+=target[:,:,0].sum(1)
            if (denominator==0).any():raise ValueError("No scored observed motion")
            scores.append((numerator/denominator).numpy())
    return np.concatenate(scores)


def fit_saits(width,seed,train,validation,folder,epochs=20,patience=5):
    torch.manual_seed(seed);model=make_saits(width)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    loader=DataLoader(TensorDataset(torch.tensor(train.X),torch.tensor(train.feature_mask)),
                      batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(seed))
    random=torch.Generator().manual_seed(seed+1000)
    best=float("inf");stale=0;history=[];started=time.perf_counter();best_epoch=None
    for epoch in range(1,epochs+1):
        model.train();numerator=denominator=0
        for values,valid in loader:
            blocks=torch.zeros((len(values),6),dtype=torch.bool)
            blocks.scatter_(1,torch.rand((len(values),6),generator=random).argsort(1)[:,:2],True)
            inputs,target=hidden_inputs(values,valid,blocks)
            prediction=model(inputs)["reconstruction"]
            loss=masked_mse(prediction,values,target)
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite SAITS loss")
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            count=int(target.sum());numerator+=float(loss.detach())*count;denominator+=count
        value=float(saits_scores(model,validation.X,validation.feature_mask).mean())
        history.append({"epoch":epoch,"train_masked_mse":numerator/denominator,"original_validation_motion_mse":value})
        print(f"saits width={width} seed={seed} epoch={epoch} validation_motion_mse={value:.6f}",flush=True)
        if value<best-1e-5:
            best=value;best_epoch=epoch;stale=0;torch.save(model.state_dict(),folder/"weights.pt")
        else:stale+=1
        if stale>=patience:break
    model.load_state_dict(torch.load(folder/"weights.pt",weights_only=True,map_location="cpu"))
    return model,history,{"best_epoch":best_epoch,"epochs_run":len(history),"checkpoint_motion_mse":best,
                          "training_seconds":time.perf_counter()-started,"parameters":sum(p.numel() for p in model.parameters())}


def make_usad(latent):
    source=(ROOT/"vendor/usad/usad.py").read_text(encoding="utf-8")
    tree=ast.parse(source)
    classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in ["Encoder","Decoder","UsadModel"]]
    if [n.name for n in classes] != ["Encoder","Decoder","UsadModel"]:
        raise ValueError("Unexpected public USAD source")
    namespace={"torch":torch,"nn":nn,"__name__":"reviewed_usad"}
    exec(compile(ast.fix_missing_locations(ast.Module(body=classes,type_ignores=[])),"public_usad_core","exec"),namespace)
    return namespace["UsadModel"](390,latent)


def fit_usad_scaling(x,mask):
    lo=[];scale=[];fill=[]
    for j in range(13):
        v=x[:,:,j][mask[:,:,j]].astype(float)
        if not len(v):raise ValueError("Train feature has no observations")
        lower=float(v.min());upper=float(v.max())
        lo.append(lower);scale.append(upper-lower if upper>lower else 1.)
        fill.append(float(np.median(v)))
    return {"lower":lo,"range":scale,"median":fill,"fit":"original Train observed values only"}


def unit_values(values,valid,scaling):
    lower=torch.tensor(scaling["lower"],dtype=values.dtype,device=values.device)
    scale=torch.tensor(scaling["range"],dtype=values.dtype,device=values.device)
    median=torch.tensor(scaling["median"],dtype=values.dtype,device=values.device)
    return (torch.where(valid,values,median)-lower)/scale


def usad_outputs(model,batch):
    latent=model.encoder(batch)
    first=model.decoder1(latent);second=model.decoder2(latent)
    chained=model.decoder2(model.encoder(first))
    return first,second,chained


def usad_scores(model,scaling,x,mask,batch_size=128):
    model.eval();scores=[]
    with torch.no_grad():
        scale=float(scaling["range"][0])
        for start in range(0,len(x),batch_size):
            values=torch.tensor(x[start:start+batch_size],dtype=torch.float32)
            valid=torch.tensor(mask[start:start+batch_size],dtype=torch.bool)
            unit=unit_values(values,valid,scaling)
            first,_,chained=usad_outputs(model,unit.reshape(len(values),-1))
            first=first.reshape_as(values);chained=chained.reshape_as(values)
            error=.5*((unit[:,:,0]-first[:,:,0])*scale).square()+.5*((unit[:,:,0]-chained[:,:,0])*scale).square()
            error=torch.where(valid[:,:,0],error,0)
            count=valid[:,:,0].sum(1)
            if (count==0).any():raise ValueError("No scored observed motion")
            scores.append((error.sum(1)/count).numpy())
    return np.concatenate(scores)


def fit_usad(latent,seed,train,validation,folder,epochs=20,patience=5):
    torch.manual_seed(seed);model=make_usad(latent)
    scaling=fit_usad_scaling(train.X,train.feature_mask)
    optimizer1=torch.optim.Adam(list(model.encoder.parameters())+list(model.decoder1.parameters()),lr=.001)
    optimizer2=torch.optim.Adam(list(model.encoder.parameters())+list(model.decoder2.parameters()),lr=.001)
    loader=DataLoader(TensorDataset(torch.tensor(train.X),torch.tensor(train.feature_mask)),
                      batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(seed))
    history=[];best=float("inf");stale=0;best_epoch=None;started=time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train();sums=np.zeros(2);batches=0
        for values,valid in loader:
            unit=unit_values(values,valid,scaling);batch=unit.reshape(len(values),-1);target=valid.reshape(len(values),-1)
            # Clear every parameter before each objective to prevent stale gradients crossing the two updates.
            model.zero_grad(set_to_none=True)
            first,second,chained=usad_outputs(model,batch)
            loss1=masked_mse(first,batch,target)/epoch+(1-1/epoch)*masked_mse(chained,batch,target)
            if not torch.isfinite(loss1):raise RuntimeError("Nonfinite USAD loss1")
            loss1.backward();optimizer1.step()
            model.zero_grad(set_to_none=True)
            first,second,chained=usad_outputs(model,batch)
            loss2=masked_mse(second,batch,target)/epoch-(1-1/epoch)*masked_mse(chained,batch,target)
            if not torch.isfinite(loss2):raise RuntimeError("Nonfinite USAD loss2")
            loss2.backward();optimizer2.step();model.zero_grad(set_to_none=True)
            sums += [float(loss1.detach()),float(loss2.detach())];batches+=1
        value=float(usad_scores(model,scaling,validation.X,validation.feature_mask).mean())
        history.append({"epoch":epoch,"train_objective1":sums[0]/batches,"train_objective2":sums[1]/batches,
                        "original_validation_motion_mse":value})
        print(f"usad latent={latent} seed={seed} epoch={epoch} validation_motion_mse={value:.6f}",flush=True)
        if value<best-1e-5:
            best=value;best_epoch=epoch;stale=0;torch.save(model.state_dict(),folder/"weights.pt")
        else:stale+=1
        if stale>=patience:break
    model.load_state_dict(torch.load(folder/"weights.pt",weights_only=True,map_location="cpu"))
    return (model,scaling),history,{"best_epoch":best_epoch,"epochs_run":len(history),"checkpoint_motion_mse":best,
                                  "training_seconds":time.perf_counter()-started,"scaling":scaling,
                                  "parameters":sum(p.numel() for p in model.parameters())}


def score_bundle(name,bundle,x,mask):
    if name in ["lof","isolation_forest","pca"]:return classical_scores(bundle,x,mask)
    if name=="saits":return saits_scores(bundle,x,mask)
    if name=="usad":return usad_scores(bundle[0],bundle[1],x,mask)
    raise ValueError(name)


def reload_bundle(name,folder):
    folder=Path(folder);meta=json.loads((folder/"fit.json").read_text(encoding="utf-8"))
    if name in ["lof","isolation_forest","pca"]:return joblib.load(folder/"model.joblib")
    model=make_saits(int(meta["setting"])) if name=="saits" else make_usad(int(meta["setting"]))
    model.load_state_dict(torch.load(folder/"weights.pt",weights_only=True,map_location="cpu"))
    return (model,meta["scaling"]) if name=="usad" else model
