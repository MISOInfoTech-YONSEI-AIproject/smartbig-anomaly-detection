"""Anonymous illustrations; model input length and display zoom are separate."""
import numpy as np
import pandas as pd


def evidence_figures(result):
    from review import plt, savefig
    root=result['root'];figdir=root/'figures'
    c=pd.read_csv(root/'summary/window_length_comparison.csv')
    c=c.loc[c.split.eq('train')].sort_values('length_samples')
    fig,ax=plt.subplots(1,2,figsize=(11,4.5))
    labels=c.length_samples.astype(str);colors=['#b9c3ce' if x!=result['config']['window_samples'] else '#156c8a' for x in c.length_samples]
    ax[0].bar(labels,c.observation_retention*100,color=colors);ax[0].set_ylim(0,103)
    for i,v in enumerate(c.observation_retention*100):ax[0].text(i,v+1,f'{v:.2f}%',ha='center',fontsize=9)
    ax[0].set_ylabel('Retained training observations (%)');ax[0].set_title('Same quality criteria, nonoverlapping windows')
    ax[1].plot(labels,c.observation_retention*100,'o-',color='#156c8a');ax[1].set_ylim(94,100)
    ax[1].set_title('Zoomed retention axis: 94 to 100%');ax[1].set_ylabel('Retained training observations (%)')
    for a in ax:a.set_xlabel('Window length in 1-minute samples');a.grid(axis='y',alpha=.15)
    fig.suptitle('Input length choice: training-data retention, not model accuracy')
    savefig(fig,figdir/'12_window_length_evidence.png')
    d=pd.read_csv(root/'summary/real_signal_preservation.csv')
    d=d.loc[d.table.eq('motion') & d.boundary_policy.eq('observed_run')].copy()
    names=d.method.str.replace('_observed_run','',regex=False)
    fig,ax=plt.subplots(1,2,figsize=(11,4.5))
    ax[0].bar(names,d.sharp_change_ratio_median*100,color='#156c8a')
    ax[0].set_ylabel('Median after / before change (%)')
    ax[0].set_title(f'Large raw changes: {int(d.sharp_pairs.iloc[0]):,} shared pairs')
    ax[1].bar(names,d.state_change_ratio_median*100,color='#d98d29')
    ax[1].set_title(f'State changes: {int(d.state_change_pairs_compared.iloc[0]):,} shared nonzero pairs')
    for a in ax:a.axhline(100,color='#8495a7',ls='--',lw=.8);a.grid(axis='y',alpha=.15)
    fig.suptitle('Motion distortion on common timestamps; not event-detection accuracy')
    savefig(fig,figdir/'13_real_change_preservation.png')
    m=result['processed']['motion'];candidates=[]
    for _,g in m.loc[m.split.eq('train')].groupby('stream_id',sort=True):
        g=g.sort_values('time').reset_index(drop=True)
        for _,part in g.groupby(g.time.diff().dt.total_seconds().ne(60).cumsum()):
            part=part.reset_index(drop=True)
            if len(part)<30:continue
            valid=(part['움직임지수__ma3_observed_run'].notna() & part['움직임지수__ma3_observed_run'].shift().notna()
                & ~part.conflict & ~part.conflict.shift(fill_value=True))
            delta=part['움직임지수'].diff().abs().where(valid)
            if delta.notna().any():candidates.append((float(delta.max()),part,int(delta.idxmax())))
    if candidates:
        _,g,i=max(candidates,key=lambda item:item[0])
        start=max(0,min(i-15,len(g)-30));full=g.iloc[start:start+30].reset_index(drop=True)
        peak=i-start;zstart=max(0,min(peak-7,15));stop=zstart+15
        fig,ax=plt.subplots(3,1,figsize=(11,9));t=np.arange(30)
        for a,ids in [(ax[0],np.arange(30)),(ax[1],np.arange(zstart,stop))]:
            a.plot(t[ids],full['움직임지수'].iloc[ids],'.-',color='#8495a7',label='Raw observations')
            a.plot(t[ids],full['움직임지수__ma3_observed_run'].iloc[ids],'.-',color='#156c8a',label='MA3, observed run')
            a.legend(fontsize=8);a.set_ylabel('Motion value');a.grid(alpha=.15)
        ax[0].axvspan(zstart,stop-1,color='#d98d29',alpha=.15)
        ax[0].set_title('30-sample context; shaded area is the 15-sample zoom below')
        ax[1].set_title('15-sample view only: stored model input remains 30 samples')
        ax[2].plot(t,full.motion_residual_observed_run,'.-',color='#a15575',label='Raw minus MA3')
        ax[2].axhline(0,color='#8495a7',lw=.7);ax[2].legend(fontsize=8);ax[2].grid(alpha=.15)
        ax[2].set_ylabel('Residual');ax[2].set_xlabel('Minutes since anonymized example start')
        savefig(fig,figdir/'14_motion_15step_zoom.png')
