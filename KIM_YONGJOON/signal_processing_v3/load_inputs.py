"""Load real model inputs; no training or fabricated normal labels.

Example: batch = load_inputs('results_private/model_input/train.npz')
         X = batch['sequence_input']  # values + feature availability, [N,30,56]
         valid_steps = batch['time_mask']
"""
from pathlib import Path
import numpy as np
import json

def load_inputs(path,require_labels=False,profile="full"):
    """Keep full export; select a frozen training-defined profile when requested."""
    with np.load(Path(path),allow_pickle=False) as a:batch={k:a[k] for k in a.files}
    X=batch['X'];M=batch['feature_mask'];T=batch['time_mask']
    if X.ndim!=3 or M.shape!=X.shape or T.shape!=X.shape[:2]:raise ValueError('Tensor/mask shapes do not match')
    if not np.isfinite(X).all():raise ValueError('Nonfinite model input')
    if (X[~M]!=0).any() or M[~T].any():raise ValueError('Mask storage invariant failed')
    if require_labels and not batch['label_mask'].all():raise ValueError('Confirmed labels are required. y=-1 is unknown, never normal.')
    if profile!='full':
        spec=json.loads((Path(path).parent/'feature_profiles.json').read_text())
        if profile not in spec['profiles']:raise ValueError('Unknown feature profile: '+profile)
        wanted=spec['profiles'][profile];names=batch['feature_names'].tolist()
        indices=[names.index(n) for n in wanted]
        X=X[:,:,indices];M=M[:,:,indices]
        batch['X']=X;batch['feature_mask']=M;batch['feature_names']=batch['feature_names'][indices]
    batch['sequence_input']=np.concatenate([X,M.astype(np.float32)],axis=-1)
    batch['sequence_input'][~T]=0
    return batch

def input_smoke_check(path):
    """Deterministic aggregation checks shape/masking only, not model accuracy."""
    batch=load_inputs(path);X=batch['sequence_input'];T=batch['time_mask']
    pooled=(X*T[...,None]).sum(axis=1)/np.maximum(T.sum(axis=1,keepdims=True),1)
    assert np.isfinite(pooled).all()
    return {'windows':len(X),'sequence_shape':list(X.shape),'pooled_shape':list(pooled.shape),'finite':True,'trained':False}
