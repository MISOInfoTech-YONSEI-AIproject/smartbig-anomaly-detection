"""Regular-grid signal filters. Missing values/boundaries break every filter.

Causal outputs use only samples at or before t; offline outputs are comparisons.
No filter overwrites raw observations. Units are never inferred or converted.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, savgol_filter

CAUSAL = ('ma3', 'ma5', 'ma7', 'ema3', 'median3')
OFFLINE = ('sg5_offline', 'butter6_offline')

def finite_runs(values, boundary=None):
    values=np.asarray(values,dtype=float)
    boundary=np.zeros(len(values),bool) if boundary is None else np.asarray(boundary,bool)
    starts=[]; start=None
    for i in range(len(values)):
        if start is not None and (boundary[i] or not np.isfinite(values[i])):
            starts.append((start,i));start=None
        if start is None and np.isfinite(values[i]):start=i
    if start is not None:starts.append((start,len(values)))
    return starts

def filter_signal(values, boundary=None, step_seconds=60):
    x=np.asarray(values,dtype=float)
    out={m:np.full(len(x),np.nan) for m in CAUSAL+OFFLINE}
    # Illustrative slow-trend cutoff: period of 6 samples; not a clinical band.
    sos=butter(2,1/(6*step_seconds),fs=1/step_seconds,output='sos')
    for a,b in finite_runs(x,boundary):
        n=b-a
        if n<3:continue
        s=pd.Series(x[a:b])
        for w in (3,5,7):out[f'ma{w}'][a:b]=s.rolling(w,min_periods=w).mean()
        out['median3'][a:b]=s.rolling(3,min_periods=3).median()
        out['ema3'][a:b]=s.ewm(span=3,adjust=False,min_periods=3).mean()
        if n>=5:
            z=savgol_filter(x[a:b],5,2,mode='interp')
            # Do not publish edge-polynomial estimates as interior estimates.
            out['sg5_offline'][a+2:b-2]=z[2:-2]
        if n>=21:
            z=sosfiltfilt(sos,x[a:b],padlen=9)
            out['butter6_offline'][a+9:b-9]=z[9:-9]
    return out

def trailing_hampel_flag(x,boundary=None,window=7,multiplier=3):
    """Past-only robust candidate flag; never replace a candidate automatically."""
    x=np.asarray(x,dtype=float);out=np.full(len(x),np.nan)
    for a,b in finite_runs(x,boundary):
        for i in range(a+window,b):
            past=x[i-window:i];med=np.median(past);mad=np.median(np.abs(past-med))
            if mad>0:out[i]=float(abs(x[i]-med)>multiplier*1.4826*mad)
    return out

def observation_age(x,step_seconds=60):
    # -1 means no earlier observation in this split/stream, not age zero.
    x=np.asarray(x,dtype=float);last=None;out=np.empty(len(x),dtype=float)
    for i,v in enumerate(x):
        if np.isfinite(v):last=i
        out[i]=-1 if last is None else (i-last)*step_seconds
    return out

def max_missing_run(x):
    best=run=0
    for v in np.asarray(x):
        run=0 if np.isfinite(v) else run+1;best=max(best,run)
    return best
