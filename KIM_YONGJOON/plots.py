"""재실행 가능한 EDA 그림. 영어 축 이름을 사용해 Colab 글꼴 설치를 피한다."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from preprocess import NUM

LABELS={'움직임지수':'Motion index (unit unconfirmed)','부동시간':'Immobility value (unit unconfirmed)',
        'c05':'Gateway c05 (meaning/unit unconfirmed)','c06':'Gateway c06 (meaning unconfirmed)',
        'c08':'Gateway c08 (meaning/unit unconfirmed)','나이':'Age (years, text parsed)',
        '점수':'Legacy rule score','통합점수':'Integrated score','우선순위':'Priority field'}

def make_plots(result, output_dir=None):
    out=Path(output_dir or result['output_dir']/'figures');out.mkdir(parents=True,exist_ok=True)
    s=result['summary'];clean=result['clean'];paths=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                        'axes.spines.right':False,'figure.facecolor':'white','axes.titlepad':12})
    def finish(fig,name):
        fig.tight_layout();p=out/name;fig.savefig(p,dpi=140,bbox_inches='tight');plt.close(fig);paths.append(p)

    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for ax,name in zip(axs,['gateway','motion']):
        d=clean[name];cols=NUM[name];rates=d[cols].isna().mean()*100
        ax.bar([LABELS[c].split(' (')[0] for c in cols],rates,color='#237b88')
        for i,v in enumerate(rates):ax.text(i,v+.2,f'{v:.2f}%',ha='center')
        ax.set(title=f'{name}: numeric missingness',ylabel='Missing cells (%)',ylim=(0,max(12,rates.max()*1.2)))
    finish(fig,'01_sensor_missingness.png')

    fig,axs=plt.subplots(2,3,figsize=(14,8))
    entries=[('gateway','c05'),('gateway','c08'),('motion','움직임지수'),('motion','부동시간')]
    for ax,(name,col) in zip(axs.flat,entries):
        x=clean[name][col].dropna().astype(float);ax.hist(x,bins=55,color='#237b88',alpha=.85)
        ax.set(title=LABELS[col],ylabel='Records',yscale='log')
    ax=axs.flat[4]
    for unit,g in clean['gateway'].groupby('c07',dropna=False):
        x=g['c06'].dropna().astype(float)
        if len(x):ax.hist(x,bins=40,histtype='step',label=str(unit),density=True)
    ax.set(title='c06 by unit-text candidate (no conversion)',ylabel='Density');ax.legend(fontsize=8)
    axs.flat[5].axis('off');axs.flat[5].text(.04,.8,'Full-range distributions shown.\nZeros and extremes are retained.\n\nc05 / c06 / c08 roles are unconfirmed.\nNo physiological cutoffs applied.',va='top',linespacing=1.7)
    finish(fig,'02_sensor_distributions.png')

    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for ax,name in zip(axs,['gateway','motion']):
        z=s['time_interval_counts'];z=z[z.table==name].sort_values('count',ascending=False).head(8)
        ax.bar(z.seconds.astype(int).astype(str),z['count'],color='#596f9b')
        ax.set(title=f'{name}: within-entity time intervals',xlabel='Seconds (top 8 frequencies)',ylabel='Consecutive pairs',yscale='log')
    finish(fig,'03_time_intervals.png')

    fig,axs=plt.subplots(2,1,figsize=(13,7))
    for ax,name,col in zip(axs,['gateway','motion'],['c05','움직임지수']):
        d=clean[name];pid='c02' if name=='gateway' else '환자번호';time='c04' if name=='gateway' else '측정일시'
        # 결측이 많은 그룹을 동일한 기준으로 자동 선택. 실제 식별자는 그림에 쓰지 않는다.
        target=d.assign(_miss=d[col].isna()).groupby(pid)['_miss'].sum().idxmax()
        g=d.loc[d[pid]==target].sort_values(time)
        ax.plot(g[time],g[col].astype(float),lw=1,label='Observed / gap retained',color='#237b88')
        if name=='motion':
            v=result['variants'][('motion','offline_short_gap')].loc[g.index]
            changed=g[col].isna()&v[col].notna();ax.scatter(g.loc[changed,time],v.loc[changed,col].astype(float),color='#d27832',label='Short-gap filled',zorder=4)
        ax.set(title=f'{name}: one entity with many missing observations',ylabel=LABELS[col]);ax.legend(loc='upper right',fontsize=8)
    finish(fig,'04_time_series_missing_case.png')

    j=result['joined'];ok=j['motion_row_id'].notna()
    if ok.any():
        candidates=j.loc[ok & j['c05_iqr_candidate']]
        with_equipment=candidates.loc[candidates.equipment_row_id.notna()]
        if len(with_equipment):candidates=with_equipment
        target=candidates.groupby('patient_id').size().idxmax() if len(candidates) else j.loc[ok].groupby('patient_id').size().idxmax()
        g=j[j.patient_id==target].sort_values('time')
        fig,axs=plt.subplots(5,1,figsize=(13,12),sharex=True)
        axs[0].plot(g.time,g.c05.astype(float),color='#237b88');axs[0].set_ylabel('c05 (unknown)')
        candidates=g.c05_iqr_candidate
        axs[0].scatter(g.loc[candidates,'time'],g.loc[candidates,'c05'].astype(float),color='#bd5150',s=18,label='3IQR candidate');axs[0].legend(loc='upper right')
        axs[1].plot(g.time,g['움직임지수'].astype(float),color='#d27832');axs[1].set_ylabel('Motion index')
        q=g.c09.map({'GOOD':2,'FAIR':1,'POOR':0}).astype(float)
        axs[2].scatter(g.time,q,s=10);axs[2].set(yticks=[0,1,2],yticklabels=['POOR','FAIR','GOOD'],ylabel='c09 text')
        state=g.equipment_state.map({'정상':2,'주의':1,'고장':0}).astype(float)
        axs[3].scatter(g.time,state,s=12,color='#596f9b')
        axs[3].set(yticks=[0,1,2],yticklabels=['Failure','Caution','Normal'],ylabel='Equipment\nlast log state')
        axs[4].plot(g.time,g.equipment_age_seconds/3600,color='#596f9b');axs[4].set_ylabel('Equipment log\nage (hours)')
        if not g.equipment_row_id.notna().any():
            axs[4].text(.5,.5,'No prior equipment log within configured tolerance',ha='center',transform=axs[4].transAxes)
        fig.suptitle('One entity: past-only context, provisional joins; gaps mean no matched context',y=1.01)
        finish(fig,'05_aligned_context.png')

    fig,axs=plt.subplots(1,2,figsize=(13,4.5))
    comparison=s['method_comparison']; methods=['preserve_flags','dropna_all_columns','complete_required_only','offline_short_gap']
    short=['Preserve','Drop all NA','Required only','Short-gap (offline)']
    for ax,name in zip(axs,['gateway','motion']):
        z=comparison[comparison.table==name].set_index('method').reindex(methods)
        labels=short if name=='motion' else short[:3]+['Not applied (gateway)']
        ax.bar(labels,z.retention_rate*100,color=['#237b88','#bd5150','#596f9b','#d27832'])
        ax.tick_params(axis='x',rotation=20);ax.set(title=name,ylabel='Rows retained (%)',ylim=(0,112))
        for i,v in enumerate(z.retention_rate*100):ax.text(i,v+1,f'{v:.1f}%',ha='center')
    finish(fig,'06_method_retention.png')

    fig,axs=plt.subplots(1,2,figsize=(12,4))
    eq=clean['equipment'];counts=eq['상태'].replace({'정상':'Normal','주의':'Caution','고장':'Failure'}).value_counts()
    axs[0].bar(counts.index,counts.values,color='#596f9b');axs[0].set(title='Equipment status text',ylabel='Log records')
    rates=eq[['오류코드','메모']].isna().mean()*100
    axs[1].bar(['Error code','Memo'],rates,color='#d27832');axs[1].set(title='Equipment: optional-field missingness',ylabel='Missing (%)',ylim=(0,100))
    finish(fig,'07_equipment_quality.png')

    fig,axs=plt.subplots(1,3,figsize=(14,4))
    p=clean['patients'];axs[0].hist(p['나이'].dropna().astype(float),bins=25,color='#237b88');axs[0].set(title='Patient age',ylabel='Patients')
    gender=p['성별'].replace({'남':'M (Korean)','여':'F (Korean)'}).fillna('Missing').value_counts()
    axs[1].bar(gender.index,gender.values,color='#596f9b');axs[1].set(title='Sex codes: 1 / 2 / U unconfirmed');axs[1].tick_params(axis='x',rotation=45)
    dev=clean['devices'];counts=dev.groupby('장비번호')['환자번호'].nunique().value_counts().sort_index()
    axs[2].bar(counts.index.astype(str),counts.values,color='#d27832');axs[2].set(title='Patients per device ID in snapshot',xlabel='Distinct patients',ylabel='Device IDs')
    finish(fig,'08_registry_quality.png')

    fig,axs=plt.subplots(1,3,figsize=(14,4))
    h=clean['history'];counts=h['판정출처'].replace({'관리자판정':'Admin','시나리오':'Scenario'}).value_counts()
    axs[0].bar(counts.index,counts.values,color='#237b88');axs[0].set(title='Label provenance',ylabel='Records')
    counts=h['검토상태'].replace({'확정':'Confirmed','대기':'Pending','반려':'Rejected'}).value_counts()
    axs[1].bar(counts.index,counts.values,color='#596f9b');axs[1].set_title('Review state')
    axs[2].hist(clean['risk']['점수'].dropna().astype(float),bins=30,color='#d27832');axs[2].set_title('Legacy rule score (not clinical truth)')
    finish(fig,'09_legacy_label_quality.png')

    fig,axs=plt.subplots(1,2,figsize=(12,4))
    d=clean['motion'];v=result['variants'][('motion','offline_short_gap')]
    for data,label,color in [(d,'Preserved','#237b88'),(v,'Short-gap offline','#d27832')]:
        x=data['움직임지수'].dropna().astype(float)
        axs[0].hist(x,bins=np.linspace(0,max(1,x.max()),50),histtype='step',density=True,label=label,color=color)
    axs[0].set(title='Motion index: distribution comparison',ylabel='Density');axs[0].legend()
    comp=s['method_comparison'];z=comp[comp.table=='motion'].set_index('method').reindex(methods)
    axs[1].bar(short,z.outlier_candidate_rows_retained,color='#596f9b');axs[1].tick_params(axis='x',rotation=20)
    axs[1].set(title='Original statistical candidate rows retained',ylabel='Rows (not confirmed anomalies)')
    finish(fig,'10_distribution_and_candidate_preservation.png')
    return paths
