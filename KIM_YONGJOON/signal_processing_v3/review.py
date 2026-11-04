"""Signal comparison, known-truth synthetic tests, and publication-safe figures."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from filters import filter_signal, CAUSAL, OFFLINE

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120,'savefig.dpi':160})
COLORS={'raw':'#8495a7','ma3':'#156c8a','ma5':'#d98d29','ma7':'#a15575','ema3':'#48a08d','median3':'#835fba','sg5_offline':'#a96439','butter6_offline':'#344c91'}

def savefig(fig,path):
    fig.tight_layout();fig.savefig(path,bbox_inches='tight');plt.close(fig)

def synthetic_benchmark(seed=20261030):
    """Known clean signal; results do NOT establish real physiological fidelity."""
    rows=[];example=None;n=300;t=np.arange(n)
    truth=.3+.12*np.sin(2*np.pi*t/60)+.18*(t>=140)
    truth[90]+=.6;truth[210]-=.4
    for run in range(20):
        rng=np.random.default_rng(seed+run)
        for noise in ['gaussian','gaussian_plus_corruption_spikes']:
            x=truth+rng.normal(0,.08,n)
            if noise.endswith('spikes'):x[[40,170,260]]+=np.array([.6,-.6,.6])
            outputs={'raw':x,**filter_signal(x)}
            common=np.logical_and.reduce([np.isfinite(y) for y in outputs.values()])
            for method,y in outputs.items():
                err=y[common]-truth[common]
                # Reference baseline is known only in this simulation.
                base_at90=truth[90]-.6
                rows.append({'run':run,'noise':noise,'method':method,'n_common':int(common.sum()),
                  'mae':float(np.mean(np.abs(err))),'rmse':float(np.sqrt(np.mean(err**2))),
                  'snr_db_known_truth':float(10*np.log10(np.var(truth[common])/np.mean(err**2))),
                  'true_impulse_retention_at_t90':float((y[90]-base_at90)/.6)})
            if run==0 and noise=='gaussian':example=(t,truth,outputs)
    return pd.DataFrame(rows),example

def real_distortion(processed):
    rows=[]
    for name,d in processed.items():
        cols=['움직임지수'] if name=='motion' else ['c05','c06','c08']
        for col in cols:
            group=[('all',d)] if name=='motion' else d.groupby('c07',dropna=False)
            for unit,g in group:
                for suffix in (['','_observed_run'] if name=='motion' else ['']):
                    methods=[m+suffix for m in CAUSAL]
                    common=np.logical_and.reduce([g[col+'__'+method].notna().to_numpy() for method in methods])
                    x=g[col].to_numpy(float)
                    for method in methods:
                        y=g[col+'__'+method].to_numpy(float)
                        # Same timestamps within each boundary-policy comparison.
                        k=common & np.isfinite(x)
                        rows.append({'table':name,'column':col,'unit_context':str(unit),'method':method,'common_n':int(k.sum()),
                          'mae_vs_raw_not_truth':float(np.mean(np.abs(y[k]-x[k]))) if k.any() else None,
                          'max_absolute_change':float(np.max(np.abs(y[k]-x[k]))) if k.any() else None,
                          'std_ratio':float(np.std(y[k])/np.std(x[k])) if k.any() and np.std(x[k])>0 else None})
    return pd.DataFrame(rows)

def signal_figure(d,col,title,path,unit=None):
    candidate=d if unit is None else d.loc[d.c07.eq(unit)]
    counts=candidate.groupby('stream_id')[col+'__ma3'].count()
    chosen=counts.sort_values(ascending=False,kind='stable').index[0]
    g=d.loc[d.stream_id.eq(chosen)].sort_values('time').copy()
    if unit is not None:
        for c in [col]+[col+'__'+m for m in CAUSAL+OFFLINE]:g.loc[~g.c07.eq(unit),c]=np.nan
    minutes=(g.time-g.time.min()).dt.total_seconds()/60
    fig,ax=plt.subplots(3,1,figsize=(11,8),sharex=True)
    ax[0].plot(minutes,g[col],'.-',color=COLORS['raw'],label='Original observations',lw=.8,ms=3)
    ax[0].set_title(title+' | anonymized case with most eligible MA3 points')
    for method in ['ma3','ma5','ema3']:
        ax[1].plot(minutes,g[col+'__'+method],'.-',label=method,color=COLORS[method],lw=1,ms=3)
    ax[1].plot(minutes,g[col],color='#cbd4df',lw=.6,label='Original reference')
    ax[2].plot(minutes,g[col+'__residual_ma3'],'.-',color='#b44d61',lw=.8,label='Original minus MA3')
    for a in ax:a.legend(loc='upper right',fontsize=8);a.grid(alpha=.15);a.set_ylabel('Stored value')
    ax[2].set_xlabel('Minutes since stream start (gaps remain gaps)')
    savefig(fig,path)

def run_review(result):
    root=result['root'];figdir=root/'figures';p=result['processed']
    bench,example=synthetic_benchmark(result['config']['seed'])
    bench.to_csv(root/'summary/synthetic_benchmark_runs.csv',index=False)
    summary=bench.groupby(['noise','method']).agg(rmse_mean=('rmse','mean'),rmse_std=('rmse','std'),mae_mean=('mae','mean'),impulse_retention_mean=('true_impulse_retention_at_t90','mean')).reset_index()
    summary.to_csv(root/'summary/synthetic_benchmark_summary.csv',index=False)
    real_distortion(p).to_csv(root/'summary/filter_common_support.csv',index=False)
    signal_figure(p['motion'],'움직임지수','Motion: before / causal filtering / residual',figdir/'01_motion_before_after.png')
    for i,c in enumerate(['c05','c06','c08'],2):
        signal_figure(p['gateway'],c,f'Gateway {c}: unit-context ml (physical meaning unconfirmed)',figdir/f'0{i}_gateway_{c}_before_after.png',unit='ml')
    t,truth,out=example
    fig,ax=plt.subplots(2,1,figsize=(11,7),sharex=True)
    for a in ax:a.plot(t,truth,'k-',lw=1.4,label='Known clean synthetic truth');a.plot(t,out['raw'],color='#cbd4df',lw=.8,label='Added Gaussian noise');a.grid(alpha=.15)
    for method in ['ma3','ma5','ma7']:ax[0].plot(t,out[method],color=COLORS[method],label=method,lw=1)
    for method in ['median3','sg5_offline','butter6_offline']:ax[1].plot(t,out[method],color=COLORS[method],label=method,lw=1)
    ax[0].set_title('Synthetic stress test: smoothing can suppress a real impulse');ax[1].set_xlabel('Sample (1 sample = 1 minute)')
    for a in ax:a.legend(ncol=3,fontsize=8);a.set_ylabel('Synthetic value')
    savefig(fig,figdir/'05_synthetic_signal_preservation.png')
    d=pd.read_csv(root/'summary/filter_comparison.csv');s=d.loc[d.table.eq('motion')&d.method.isin(['ma3','ma5','ma7','ma3_observed_run','ema3_observed_run','sg5_offline_observed_run','butter6_offline_observed_run'])].copy()
    s['method']=s.method.str.replace('_observed_run',' / run').str.replace('_offline',' / off')
    fig,ax=plt.subplots(1,2,figsize=(11,4));ax[0].bar(s.method,s.coverage*100,color='#156c8a');ax[0].set_ylabel('Eligible outputs / observations (%)');ax[0].set_title('Actual motion filter coverage')
    ax[1].bar(s.method,s.zeros_changed_n,color='#a15575');ax[1].set_title('Observed zeros changed in derived channel');ax[1].set_ylabel('Count (raw zeros unchanged)')
    for a in ax:a.tick_params(axis='x',rotation=40);a.grid(axis='y',alpha=.15)
    savefig(fig,figdir/'06_filter_coverage_and_zero_distortion.png')
    with np.load(root/'model_input/train.npz',allow_pickle=False) as a:
        ix=int(np.argmax(a['time_mask'].sum(axis=1)));X=a['X'][ix];M=a['feature_mask'][ix];names=a['feature_names']
    selected=[list(names).index(n) for n in ['motion_raw','motion_ma3_observed_run','motion_residual_observed_run','motion_ma3']]
    fig,ax=plt.subplots(2,1,figsize=(11,6));ax[0].plot(np.where(M[:,selected],X[:,selected],np.nan));ax[0].legend(names[selected],ncol=2,fontsize=8);ax[0].set_title('Fixed 30-step input: available values shown; missing values hidden');ax[0].set_ylabel('Training-median / IQR scale')
    ax[1].imshow(M.T,aspect='auto',interpolation='nearest',cmap='Blues',vmin=0,vmax=1);ax[1].set_yticks(range(len(names)),names,fontsize=6);ax[1].set_xlabel('Step in window (1 minute); blue = available, white = unavailable')
    savefig(fig,figdir/'07_model_input_and_masks.png')
    lengths=[]
    for name,d in p.items():
        for _,g in d.groupby('stream_id'):lengths.append({'table':name,'grid_length':len(g)})
    lengths=pd.DataFrame(lengths)
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for name,g in lengths.groupby('table'):ax[0].hist(g.grid_length,bins=20,alpha=.5,label=name)
    ax[0].set_title('Original aligned stream lengths');ax[0].set_xlabel('1-minute samples');ax[0].legend()
    shapes=result['readiness']['shapes'];ax[1].bar(list(shapes),[v[0] for v in shapes.values()],color=['#156c8a','#d98d29','#a15575']);ax[1].set_title('30-step windows after quality checks');ax[1].set_ylabel('Windows')
    savefig(fig,figdir/'08_lengths_and_temporal_split.png')
    lengths.groupby('table').grid_length.agg(['count','min','median','max']).to_csv(root/'summary/stream_length_summary.csv')
    d=p['motion'];counts=d.groupby('stream_id')['움직임지수__ma3_observed_run'].count()
    g=d.loc[d.stream_id.eq(counts.sort_values(ascending=False,kind='stable').index[0])].sort_values('time')
    t=(g.time-g.time.min()).dt.total_seconds()/60
    fig,ax=plt.subplots(3,1,figsize=(11,8),sharex=True)
    for a in ax[:2]:a.plot(t,g['움직임지수'],color='#b9c3ce',lw=.8,label='Original');a.grid(alpha=.15);a.set_ylabel('Motion value')
    ax[0].plot(t,g['움직임지수__ma3'],'.-',lw=1,color='#156c8a',label='MA3: reset on context changes');ax[0].set_title('Boundary-policy comparison: coverage versus mixing changed states')
    ax[1].plot(t,g['움직임지수__ma3_observed_run'],'.-',lw=1,color='#d98d29',label='MA3: continuous observations, states may change')
    ax[2].plot(t,g.motion_residual_observed_run,color='#a15575',lw=1,label='Original minus observed-run MA3');ax[2].set_ylabel('Residual');ax[2].set_xlabel('Minutes since anonymized stream start')
    for a in ax:a.legend(fontsize=8,loc='upper right')
    savefig(fig,figdir/'09_ma_boundary_policy_comparison.png')
    from evidence_figures import evidence_figures
    evidence_figures(result)
    print('Signal review: 12 generated figures and comparison tables saved',flush=True)
