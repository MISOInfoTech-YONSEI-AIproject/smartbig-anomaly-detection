from pathlib import Path
import os,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from paths import ROOT,OUT

font_path=os.environ.get('MODEL_KOREAN_FONT')
if font_path:
    font_manager.fontManager.addfont(font_path)
    family=font_manager.FontProperties(fname=font_path).get_name()
else:family='Nanum Gothic'
plt.rcParams.update({'font.family':family,'font.size':13,'axes.unicode_minus':False,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#CBD5DE','axes.labelcolor':'#243746','text.color':'#152C3B',
    'xtick.color':'#526574','ytick.color':'#526574','figure.facecolor':'#FAFAF7',
    'axes.facecolor':'#FAFAF7','savefig.facecolor':'#FAFAF7'})
F=ROOT/'figures';F.mkdir(exist_ok=True)
C=['#64748B','#087F8C','#537B99','#BD7738']
def save(fig,name):
    fig.savefig(F/(name+'.png'),dpi=180,bbox_inches='tight');plt.close(fig)

b=json.loads((OUT/'benchmark.json').read_text());c=json.loads((OUT/'chronos_benchmark.json').read_text())
names=['최근 30분 평균','PatchTST','PatchTSMixer','Chronos-2 Small']
vals=[b['baselines']['context_mean']['validation']['rmse']]+[np.mean([r['metrics']['validation']['rmse'] for r in b['neural_runs'] if r['model']==n]) for n in ['patchtst','patchtsmixer']]+[c['metrics']['validation']['rmse']]
fig,ax=plt.subplots(figsize=(11,4.7));ys=np.arange(4)
ax.barh(ys,vals,color=C,height=.54);ax.set_yticks(ys,names);ax.invert_yaxis();ax.set_xlim(0,.20)
ax.set_xlabel('검증 RMSE · 낮을수록 작은 오차');ax.set_title('모델 비교',loc='left',fontsize=21,pad=18)
for y,v in zip(ys,vals):ax.text(v+.003,y,f'{v:.5f}',va='center',fontsize=14)
fig.text(.14,-.02,'동일한 검증 644개 · 소형 모델 3회 평균 · Chronos 추가 학습 없이 실행',fontsize=11)
save(fig,'validation_rmse')

d=json.loads((OUT/'data_audit.json').read_text())['stats'];splits=['train','validation','test']
fig,ax=plt.subplots(figsize=(11,4.7));x=np.arange(3);bottom=np.zeros(3)
for key,label,col in [('forecast_windows','예측 비교','#087F8C'),('no_next_in_sequence','다음 시점 없음','#94A3B8'),('unobserved_target','다음 값 무효','#D5A477')]:
    v=np.array([d[s][key] for s in splits]);ax.bar(x,v,bottom=bottom,color=col,label=label,width=.55)
    for i,z in enumerate(v):
        if z>=100:ax.text(i,bottom[i]+z/2,f'{z:,}',ha='center',va='center',fontsize=12,color='white' if key=='forecast_windows' else '#152C3B')
    bottom+=v
ax.set_xticks(x,['학습','검증','평가']);ax.set_ylabel('30시점 묶음 수');ax.legend(frameon=False,ncol=3,loc='upper right');ax.set_ylim(0,4800)
ax.set_title('입력 범위',loc='left',fontsize=21,pad=18);save(fig,'data_coverage')

s=json.loads((OUT/'model_selection.json').read_text());chosen=next(r for r in b['neural_runs'] if r['model']=='patchtst' and r['seed']==s['seed'])
fig,(ax,ci)=plt.subplots(1,2,figsize=(12,4.6),gridspec_kw={'width_ratios':[1,1.5]})
vv=[b['baselines']['context_mean']['test']['rmse'],chosen['metrics']['test']['rmse']]
ax.bar([0,1],vv,color=C[:2],width=.55);ax.set_xticks([0,1],['30분 평균','PatchTST']);ax.set_ylim(0,.20);ax.set_title('평가 RMSE',loc='left',fontsize=18)
for i,v in enumerate(vv):ax.text(i,v+.006,f'{v:.5f}',ha='center')
delta=s['test_rmse_difference_vs_baseline'];lo,hi=s['test_patient_bootstrap_rmse_difference_95pct_interval']
ci.axvline(0,color='#94A3B8',ls='--');ci.errorbar(delta,0,xerr=[[delta-lo],[hi-delta]],fmt='o',color=C[1],capsize=8,elinewidth=3,markersize=8)
ci.set_yticks([]);ci.set_xlim(-.002,.0025);ci.set_ylim(-1,1);ci.set_title('오차 차이의 불확실성',loc='left',fontsize=18)
ci.set_xticks([-.002,-.001,0,.001,.002]);ci.set_xlabel('PatchTST - 30분 평균 RMSE');ci.text(delta,.3,f'차이 {delta:+.5f}',ha='center',fontsize=14)
fig.text(.08,-.02,'평가 672개 · 환자 150명 단위 2,000회 재추출 · 탐색적 95% 구간에 0 포함',fontsize=11)
fig.tight_layout(w_pad=3);save(fig,'test_comparison')

e=pd.read_csv(OUT/'error_analysis.csv');groups=['motion_zero','motion_positive','observed_24_to_26','observed_27_to_30']
fig,ax=plt.subplots(figsize=(11,4.7));x=np.arange(4)
for idx,(name,label,col) in enumerate([('context_mean','30분 평균',C[0]),('patchtst_selected','PatchTST',C[1])]):
    a=e[e.model.eq(name)].set_index('group').loc[groups];ax.bar(x+(idx-.5)*.32,a.mae,width=.32,label=label,color=col)
ax.set_xticks(x,['움직임 0\n120개','움직임 양수\n552개','관측 24~26개\n156개','관측 27~30개\n516개']);ax.set_ylabel('MAE');ax.legend(frameon=False)
ax.set_title('조건별 예측 오차',loc='left',fontsize=21,pad=18);fig.text(.11,-.02,'움직임값·관측 개수에 따른 분석 · 정상·위험 구분 아님',fontsize=11);save(fig,'error_groups')
print('4 evidence figures saved')
