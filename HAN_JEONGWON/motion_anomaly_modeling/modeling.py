"""Motion-only, mask-aware modeling on unchanged team preprocessing arrays."""
from __future__ import annotations
import hashlib,json,random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score,roc_auc_score,confusion_matrix

FEATURES=['mean','std','median','max','iqr','mean_absolute_step','max_absolute_step','zero_fraction']

def digest(path):
    b=Path(path).read_bytes()
    return {'sha256':hashlib.sha256(b).hexdigest(),'git_blob_sha':hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest(),'bytes':len(b)}

def canonical(x,mask):
    x=np.asarray(x,dtype=np.float32);mask=np.asarray(mask,dtype=bool)
    if x.shape!=mask.shape or x.ndim!=2 or x.shape[1]!=30:raise ValueError('Expected matching N x 30 values/mask')
    if not np.isfinite(x[mask]).all():raise ValueError('Non-finite observed value')
    return np.where(mask,x,0).astype(np.float32),mask

def quality(mask):
    run=np.zeros(len(mask),int);longest=run.copy()
    for t in range(30):run=np.where(mask[:,t],0,run+1);longest=np.maximum(longest,run)
    return (mask.sum(1)>=24)&(longest<=2)

def load_train(data):
    with np.load(Path(data)/'train_arrays.npz',allow_pickle=False) as z:
        assert not z['label_mask'].any() and (z['y']==-1).all()
        assert z['feature_names'][0]=='motion_index'
        x,m=canonical(z['X'][:,:,0],z['feature_mask'][:,:,0])
        assert quality(m).all()
        ids=z['window_ids'].copy()
    return x,m,ids

def load_evaluation(folder,split,allowed_ids=None):
    with np.load(Path(folder)/f'{split}_evaluation.npz',allow_pickle=False) as z:
        x,m=canonical(z['X'][:,:,0],z['feature_mask'][:,:,0]);y=z['y_experiment'].copy()
        ids=z['sample_ids'].astype(str);windows=z['window_ids'].astype(str)
        raw=z['X_raw'][:,:,0].copy()
    meta=pd.read_csv(Path(folder)/f'{split}_metadata.csv').set_index('sample_id').loc[ids].reset_index()
    assert (meta['experiment_label'].to_numpy()==y).all()
    assert (meta['split']==split).all() and quality(m).all()
    if allowed_ids is not None:assert set(windows)<=set(allowed_ids)
    for _,rows in meta.groupby('pair_id',sort=False):
        idx=rows.index.to_numpy();assert len(idx)==2 and set(y[idx])=={0,1}
        a,b=idx[np.argsort(y[idx])];assert np.array_equal(m[a],m[b])
        assert np.any(np.abs(x[a,m[a]]-x[b,m[a]])>1e-6)
        assert np.isfinite(raw[b,m[b]]).all() and ((raw[b,m[b]]>=-1e-6)&(raw[b,m[b]]<=1+1e-6)).all()
    return dict(x=x,m=m,y=y,meta=meta)

def features(x,mask,zero_value):
    x,mask=canonical(x,mask);out=[]
    for a,m in zip(x,mask):
        v=a[m];d=np.abs(np.diff(a))[m[1:]&m[:-1]]
        out.append([v.mean(),v.std(),np.median(v),v.max(),np.quantile(v,.75)-np.quantile(v,.25),d.mean() if len(d) else 0,d.max() if len(d) else 0,np.isclose(v,zero_value,atol=1e-5).mean()])
    return np.asarray(out,np.float64)

class Statistical:
    def __init__(self,kind,param,seed,zero_value):self.kind,self.param,self.seed,self.zero_value=kind,param,seed,zero_value
    def fit(self,x,m):
        self.scaler=StandardScaler().fit(features(x,m,self.zero_value));f=self.scaler.transform(features(x,m,self.zero_value))
        if self.kind=='LOF':self.estimator=LocalOutlierFactor(n_neighbors=int(self.param),novelty=True,n_jobs=1).fit(f)
        elif self.kind=='IsolationForest':self.estimator=IsolationForest(n_estimators=200,max_samples=int(self.param),random_state=self.seed,n_jobs=1).fit(f)
        elif self.kind=='PCA':self.estimator=PCA(n_components=float(self.param),svd_solver='full').fit(f)
        elif self.kind!='Rule':raise ValueError(self.kind)
        return self
    def score(self,x,m):
        f=self.scaler.transform(features(x,m,self.zero_value))
        if self.kind=='Rule':return np.max(np.abs(f),axis=1)
        if self.kind=='PCA':return np.mean((f-self.estimator.inverse_transform(self.estimator.transform(f)))**2,axis=1)
        return -self.estimator.score_samples(f)

class PatchMask(nn.Module):
    """One random training patch or one fixed evaluation patch, both input channels."""
    def __init__(self):super().__init__();self.block=None;self.last=None
    def forward(self,x):
        n,c,p,l=x.shape
        b=torch.randint(p,(n,),device=x.device) if self.block is None else torch.full((n,),self.block,device=x.device)
        mask=torch.zeros((n,c,p),device=x.device,dtype=torch.bool)
        mask[torch.arange(n,device=x.device),:,b]=True;self.last=mask
        return x.masked_fill(mask.unsqueeze(-1),0),mask

class Neural(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        if kind=='PatchTST':
            from transformers import PatchTSTConfig,PatchTSTForPretraining
            cfg=PatchTSTConfig(num_input_channels=2,context_length=30,patch_length=5,patch_stride=5,d_model=16,num_attention_heads=2,num_hidden_layers=1,ffn_dim=32,dropout=.1,head_dropout=.1,channel_attention=True,scaling=False,norm_type='layernorm')
            self.net=PatchTSTForPretraining(cfg);self.masker=PatchMask();self.net.model.masking=self.masker
        elif kind=='CNN1D':
            self.net=nn.Sequential(nn.Conv1d(2,16,3,padding=1),nn.GELU(),nn.Conv1d(16,8,3,padding=1),nn.GELU(),nn.Flatten(),nn.Linear(8*30,16),nn.GELU(),nn.Linear(16,30))
        else:raise ValueError(kind)
    def recover(self,x,m,block=None):
        z=torch.stack([torch.where(m,x,0),m.float()],dim=-1)
        if self.kind=='PatchTST':
            self.masker.block=block
            pred=self.net(past_values=z).prediction_output[:,0].reshape(-1,30)
            hidden=self.masker.last[:,0].repeat_interleave(5,dim=1)
        else:
            b=torch.randint(6,(len(x),),device=x.device) if block is None else torch.full((len(x),),block,device=x.device)
            hidden=(torch.arange(30,device=x.device)[None]//5)==b[:,None]
            z=z.masked_fill(hidden[:,:,None],0);pred=self.net(z.transpose(1,2))
        return pred,hidden&m
    @torch.no_grad()
    def score(self,x,m,batch_size=256):
        x,m=canonical(x,m);self.eval();result=[]
        for start in range(0,len(x),batch_size):
            a=torch.from_numpy(x[start:start+batch_size]);v=torch.from_numpy(m[start:start+batch_size])
            err=torch.zeros_like(a)
            for b in range(6):
                pred,target=self.recover(a,v,b);err+=torch.where(target,(pred-a)**2,0)
            result.extend((err.sum(1)/v.sum(1)).numpy().astype(float))
        return np.asarray(result)

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)

def train_neural(kind,seed,x,m,vx,vm,output,epochs=15,patience=3):
    seed_all(seed);model=Neural(kind);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    x=torch.from_numpy(x);m=torch.from_numpy(m);best=float('inf');wait=0;history=[]
    for epoch in range(1,epochs+1):
        model.train();total,count=0.,0
        for batch in torch.randperm(len(x)).split(128):
            a,v=x[batch],m[batch];pred,target=model.recover(a,v)
            loss=torch.where(target,(pred-a)**2,0).sum()/target.sum().clamp_min(1)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
            total+=loss.item()*int(target.sum());count+=int(target.sum())
        val_score=model.score(vx,vm);validation=float(np.average(val_score,weights=vm.sum(1)))
        history.append(dict(model=kind,seed=seed,epoch=epoch,train_masked_mse=total/count,validation_masked_mse=validation))
        if validation<best-1e-7:
            best=validation;wait=0;torch.save(dict(kind=kind,seed=seed,state_dict=model.state_dict()),output)
        else:wait+=1
        if wait>=patience:break
    model=load_neural(output);return model,history

def load_neural(path):
    obj=torch.load(path,map_location='cpu',weights_only=True);model=Neural(obj['kind']);model.load_state_dict(obj['state_dict']);model.eval();return model

def threshold_balanced(y,s):
    values=np.unique(s);candidates=np.r_[values,np.nextafter(values[-1],np.inf)]
    best=None
    for t in candidates:
        alert=s>=t;fpr=alert[y==0].mean();fnr=(~alert[y==1]).mean();key=(max(fpr,fnr),fnr,-t)
        if best is None or key<best[0]:best=(key,float(t))
    return best[1]

def metrics(y,s,t):
    tn,fp,fn,tp=confusion_matrix(y,s>=t,labels=[0,1]).ravel()
    return dict(ap=float(average_precision_score(y,s)),roc_auc=float(roc_auc_score(y,s)),f1=float(2*tp/max(2*tp+fp+fn,1)),precision=float(tp/max(tp+fp,1)),recall=float(tp/max(tp+fn,1)),reference_alert_rate=float(fp/max(tn+fp,1)),miss_rate=float(fn/max(tp+fn,1)),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),samples=len(y),threshold=float(t))
