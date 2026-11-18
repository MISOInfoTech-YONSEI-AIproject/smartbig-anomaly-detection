"""Render aggregate figures and write a source-backed Korean experiment README."""
from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).parent;R=ROOT/'results';F=ROOT/'figures';F.mkdir(exist_ok=True)
font=Path('C:/Windows/Fonts/NanumGothic.ttf')
if font.exists():font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']='NanumGothic'
plt.rcParams.update({'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
ranking=pd.read_csv(R/'validation_ranking.csv');best=ranking.drop_duplicates('model')
fm=pd.read_csv(R/'family_metrics.csv');selection=json.loads((R/'selection_frozen.json').read_text());chosen=json.loads((R/'selected_test_metrics.json').read_text())
colors=['#183f6b' if x==selection['model'] else '#97adbf' for x in best.model]
fig,ax=plt.subplots(figsize=(9,4.3));x=np.arange(len(best));bars=ax.bar(x,best.ap_mean,color=colors)
ax.errorbar(x,best.ap_mean,yerr=best.ap_std,fmt='none',color='#34414c',capsize=4);ax.set_xticks(x,best.model,rotation=12)
ax.set_ylim(0,1);ax.set_ylabel('Average Precision (AP)');ax.set_title('공유 변형 Validation · 모델별 선택 설정');ax.axhline(.5,color='#84909b',ls='--',lw=1)
for b,v in zip(bars,best.ap_mean):ax.text(b.get_x()+b.get_width()/2,v+.025,f'{v:.4f}',ha='center')
ax.text(0,-.27,'원본·변형 285쌍 / 이상 비율 50%인 인위적 평가 / 오차 막대: 초기값 간 표준편차',transform=ax.transAxes,fontsize=9)
fig.tight_layout();fig.savefig(F/'validation_comparison.png',bbox_inches='tight');plt.close(fig)

fig,axs=plt.subplots(1,2,figsize=(10,4.2));cm=np.array([[chosen['tn'],chosen['fp']],[chosen['fn'],chosen['tp']]])
axs[0].imshow(cm,cmap='Blues',vmin=0,vmax=285)
for i in range(2):
    for j in range(2):axs[0].text(j,i,f'{cm[i,j]}\n{cm[i,j]/285:.1%}',ha='center',va='center',fontsize=13)
axs[0].set_xticks([0,1],['경보 없음','패턴 경보']);axs[0].set_yticks([0,1],['미변형','변형']);axs[0].set_title('선정 LOF · Test 주 평가 (285쌍)')
typ=pd.read_csv(R/'type_metrics.csv');typ=typ[(typ.split=='test')&(typ.model==selection['model'])]
labels={'isolated_spike':'단일 급증','level_shift':'수준 변화','variability_increase':'변동 폭 증가\n(보조 평가)'}
xx=np.arange(len(typ));axs[1].bar(xx-.17,typ.recall,width=.34,label='변형 검출률',color='#183f6b');axs[1].bar(xx+.17,typ.reference_alert_rate,width=.34,label='짝 원본 경보 비율',color='#bc8c57')
axs[1].set_xticks(xx,[labels[t] for t in typ.transformation]);axs[1].set_ylim(0,1);axs[1].legend(fontsize=9);axs[1].set_title('유형별 결과 · 임계값은 Validation에서 고정')
fig.suptitle('실제 임상 위험 성능이 아닌, 공유된 통제 변형의 구분 결과',fontsize=11);fig.tight_layout();fig.savefig(F/'selected_test_review.png',bbox_inches='tight');plt.close(fig)

hist=pd.read_csv(R/'learning_history.csv');fig,axs=plt.subplots(1,2,figsize=(10,3.5))
for ax,kind in zip(axs,['CNN1D','PatchTST']):
    for seed,g in hist[hist.model==kind].groupby('seed'):ax.plot(g.epoch,g.validation_masked_mse,marker='.',label=f'seed {seed}')
    ax.set(title=kind,xlabel='epoch',ylabel='원본 Validation 가림 복원 MSE');ax.legend(fontsize=9)
fig.tight_layout();fig.savefig(F/'learning_curves.png',bbox_inches='tight');plt.close(fig)

table='| 모델 | 검증 AP | 검증 F1 평균 | 설정 |\n|---|---:|---:|---|\n'
for _,row in best.iterrows():
    ap=f'{row.ap_mean:.4f}'+(f' ± {row.ap_std:.4f}' if row.runs>1 else '')
    table+=f'| {row.model} | {ap} | {row.f1_mean:.4f} | {row.parameter:g} |\n'
test=fm[fm.split=='test'];testtable='| 모델 | Test AP | Test F1 | 변형 검출률 | 짝 원본 경보 비율 |\n|---|---:|---:|---:|---:|\n'
for _,row in test.iterrows():testtable+=f'| {row.model} | {row.ap:.4f} | {row.f1:.4f} | {row.recall:.2%} | {row.reference_alert_rate:.2%} |\n'

readme=f'''# 한정원 · 공통 전처리 기반 움직임 이상 패턴 모델링

공통 전처리와 주연님의 공유 평가 자료로 **규칙 기준선, LOF, Isolation Forest, PCA, 1D CNN, Hugging Face PatchTST**를 실제 학습·비교했습니다. **검증 AP 기준 후보는 LOF(이웃 20개)**입니다. 원본 위험 라벨이 미확정이므로 실제 환자 위험 분류 모델을 선정한 결과는 아닙니다.

![검증 비교](figures/validation_comparison.png)

## 결과를 먼저 보면

{table}
±는 seed 17·42·73 사이의 표준편차(ddof=0)이며 신뢰구간이 아닙니다. LOF·PCA·규칙은 결정적 실행 1회, Isolation Forest·CNN·PatchTST는 각 설정 3회입니다. 총 17회, 각 딥러닝 설정은 최대 15 epoch·patience 3으로 실행했습니다. 설정별 전체 수치는 [검증 실행표](results/validation_runs.csv)와 [순위표](results/validation_ranking.csv)에 있습니다.

모델은 주 평가의 평균 Validation AP로 고르고, 경보 임계값은 같은 검증에서 `max(짝 원본 경보 비율, 변형 미검출 비율)`을 최소화하도록 정했습니다. 동률이면 낮은 미검출 비율, 높은 임계값 순입니다. AP는 순위 평가, F1·경보율은 선택 임계값의 평가로 구분합니다. 임계값 선택에 Test는 사용하지 않았습니다.

## 같은 자료를 어떻게 사용했나요?

- 기준 커밋: `0b70dc8576543dd391081ec6f0f3cd1b144387b2`.
- 전처리: [`KIM_JUYEON/sensor_preprocessing`](../../KIM_JUYEON/sensor_preprocessing). 기존 Train 4,106 / Validation 865 / Test 877개, 구간당 30시점×13변수와 마스크를 그대로 사용했습니다. 새 환자 분할·결측 보간·공통 표준화 재학습은 하지 않았습니다.
- 최종 입력: 기존 배열의 **표준화 움직임지수 1채널과 원래 유효 마스크**. 원본 13채널은 수정하지 않았습니다. 정상·위험 정답은 학습에 쓰지 않았고, 원본 Train을 확정 정상이라고 가정하지 않습니다.
- 평가: [`KIM_JUYEON/anomaly_detection/results/evaluation_dataset/latest`](../../KIM_JUYEON/anomaly_detection/results/evaluation_dataset/latest)의 **저장된 NPZ·메타데이터를 그대로 읽었습니다.** 이 실험에서 변형을 새로 생성하지 않았습니다.
- Validation 324쌍(급증 144·수준 변화 141·변동 폭 증가 39), Test 315쌍(146·139·30). 주 평가는 각 285쌍의 급증·수준 변화이며, 변동 폭 증가는 보조 평가로 분리했습니다.
- 같은 쌍의 원본·변형본은 같은 결측 마스크를 가집니다. 값이 실제로 바뀐 유효 위치를 확인했습니다. 주 평가의 변형 비율은 인위적으로 50%이며 현장 위험 발생률이 아닙니다.
- 원본 정규화 배열과 공유 평가 NPZ는 Git blob SHA가 저장소와 일치합니다. [입력·환경·설정](results/protocol.json) · [메타데이터·정규화·지표 독립 검사](results/independent_verification.json).

## 모델 구현과 학습

| 후보 | 공개 구현 / 적용 방식 |
|---|---|
| 규칙 | 학습 표준화한 8개 움직임 특징의 절댓값 최댓값. 프로젝트의 비교 기준선 |
| LOF | scikit-learn `LocalOutlierFactor(novelty=True)`, 이웃 20·50 비교 |
| Isolation Forest | scikit-learn, 트리 200개, max_samples 128·256 비교 |
| PCA | scikit-learn full SVD, 설명분산 0.8·0.95 비교. 특징 복원 오차를 점수화 |
| CNN1D | 프로젝트 비교 기준모델. Conv1d 두 층·16차원 병목의 블록 가리기 복원 |
| PatchTST | Hugging Face Transformers 4.57.3 `PatchTSTForPretraining`. 5시점 패치 6개, d_model 16, attention head 2개, encoder 1층 |

통계 모델의 공통 특징 8개는 유효 움직임의 평균·표준편차·중앙값·최댓값·IQR·유효 인접 절대 차분 평균·최대·실제 0 비율입니다. 이 특징의 척도는 Train에서만 학습했습니다. 공유 시점 배열의 표준화를 바꾼 것은 아닙니다.

CNN과 PatchTST에는 움직임과 마스크 2채널을 넣습니다. 5시점 블록의 **값과 마스크를 함께 가리고**, 원래 유효했던 값만 복원 손실로 사용합니다. 점수는 여섯 블록을 하나씩 가려 전체 유효 위치의 제곱 복원 오차를 평균한 값입니다. 같은 움직임에서 계산한 MA3·잔차·차분은 정답 단서를 피하기 위해 입력에서 제외했습니다.

PatchTST는 **공개 아키텍처를 무작위 초기화해 로컬 학습**했으며 사전학습 가중치를 내려받은 실험은 아닙니다. 공개 encoder·복원 head를 사용하고 마스킹·손실을 현재 결측 자료에 맞췄습니다. 기본 구현의 손실을 그대로 사용했다는 뜻은 아닙니다. CNN도 공개 원본 모델을 그대로 불러온 것으로 부르지 않습니다. 코드와 적응 부분은 [modeling.py](modeling.py)에 있습니다.

두 신경망은 AdamW(lr=0.001), batch 128, CPU 4스레드, 최대 15 epoch입니다. 원본 Validation 복원 MSE로 저장 epoch를 선택한 뒤 합성 변형 AP로 후보를 비교했습니다. 모델과 입력 표현을 함께 비교한 실험이며 동일 파라미터 수·충분한 탐색을 보장하지 않습니다.

![학습 곡선](figures/learning_curves.png)

## 고정 설정의 Test 보조 확인

{testtable}
이 표는 각 모델에서 Validation으로 고른 설정의 **고정 seed 17** 결과입니다. 확률적 모델의 검증 시드 평균과 다릅니다. Test의 기존 예측 실험 사용 이력이 있어 새 독립 최종평가라고 제시하지 않습니다. PCA의 Test AP·F1이 LOF보다 높아도 Test를 보고 모델을 다시 선택하지 않았습니다.

선정 LOF의 주 평가: 변형 285개 중 **{chosen['tp']}개 검출·{chosen['fn']}개 미검출**, 짝 원본 285개 중 **{chosen['fp']}개 경보**입니다. AP {chosen['ap']:.4f}, F1 {chosen['f1']:.4f}, 변형 검출률 {chosen['recall']:.2%}, 짝 원본 경보 비율 {chosen['reference_alert_rate']:.2%}입니다. **미변형 원본이 정상 확정 자료가 아니므로 이 경보를 실제 임상 오탐이라고 해석하지 않습니다.** 현재 경보 부담과 미검출이 커 현장 운영에 바로 채택할 수준이라고 주장하지 않습니다.

![Test 혼동행렬·유형별 결과](figures/selected_test_review.png)

팀원의 최신 모델링을 참고해 공유 전처리·평가 쌍·마스크 보존·검증 선정·Test 분리를 맞췄습니다. 다만 팀원마다 입력 특징·후보·선정 지표가 달라 다른 README의 수치를 그대로 합쳐 우열을 매기지 않습니다. 이전 로컬 24→6 예측 MSE 실험과 이번 복원 기반 이상 패턴 점수도 별도 과제입니다.

## 재현과 추론

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s . -p test_modeling.py -v
python run_experiment.py --data /path/to/model_input_preparation/latest --evaluation /path/to/evaluation_dataset/latest --output run_output --epochs 15
python verify_results.py --data /path/to/model_input_preparation/latest --evaluation /path/to/evaluation_dataset/latest --output run_output
```

`run_experiment.py`는 출력 폴더의 동명 실행 결과를 갱신합니다. 재실험은 새 output 경로를 권장합니다. 보고서 그림은 실행 후 이 폴더의 `report.py`로 만들었으며, 새 출력 위치에는 해당 스크립트의 ROOT를 맞춰야 합니다. [Colab/로컬 실행 노트북](modeling_walkthrough.ipynb)도 제공합니다.

선정·임계값은 [selection_frozen.json](results/selection_frozen.json), 설정별 임계값과 지표는 [family_metrics.csv](results/family_metrics.csv), 유형별 수치는 [type_metrics.csv](results/type_metrics.csv)에 있습니다. 추론은 공통 Train 기준으로 표준화한 움직임과 마스크를 받아 완료된 30시점 구간을 평가합니다. 유효값 24개 미만·연속 무효 3개 이상은 `insufficient_data`, 임상 위험 출력은 항상 null입니다. 시점별 실시간·미래예측 모델이 아닙니다.

```bash
python inference.py --model run_output/LOCAL_ONLY/models/LOF_20_17.joblib --input /path/to/test_arrays.npz --threshold {chosen['threshold']!r} --index 0
```

원본 NPZ·환자별 점수·LOF/IF 등의 기록 포함 모델은 `LOCAL_ONLY`에만 저장합니다. LOF 저장본은 학습 특징 벡터를 포함하므로 공개 업로드에서 제외했습니다. 동일 입력으로 재실행하면 선정 모델 파일을 얻습니다. 신경망 가중치도 로컬에 보관하며 GitHub에는 업로드하지 않았습니다. 재현 명령으로 모델 가중치를 다시 생성할 수 있습니다.

## 검사와 한계

- 총 17회 학습, 전 실행 재로드·결측 NaN 치환 불변·유한 점수 확인. 단위 검사 6개 통과.
- 원본 평가 쌍의 움직임·마스크와 공통 배열 일치, 공유 메타데이터·정규화 해시, 저장 지표 12행의 독립 재계산과 모델 재추론 확인.
- 가린 블록의 입력값을 바꿔도 같은 블록 복원값이 바뀌지 않는지 검사했습니다. 여섯 블록은 각 유효 시점을 한 번씩 평가합니다.
- 임상 정답 부재, 모의 샘플·통제 변형·짧은 구간·제한된 설정 탐색의 결과입니다. 위험 라벨·게이트웨이 채널 의미를 추정해 학습하지 않았습니다.
- 전처리·필터·모델 선택에 동일 개발 자료가 반복 사용된 영향과 현장 일반화는 별도 검증이 필요합니다. 운영 알림 임계값과 SmartBIG 연계는 확정하지 않았습니다.

## 확인한 공개 구현·팀 자료

- [scikit-learn LOF](https://scikit-learn.org/1.7/modules/generated/sklearn.neighbors.LocalOutlierFactor.html), [Isolation Forest](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.IsolationForest.html), [PCA](https://scikit-learn.org/1.7/modules/generated/sklearn.decomposition.PCA.html)
- [Hugging Face PatchTST 공개 소스 v4.57.3](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/patchtst/modeling_patchtst.py), [PatchTST 논문](https://arxiv.org/abs/2211.14730)
- [주연님 공통 평가 설계](../../KIM_JUYEON/anomaly_detection/docs/evaluation_protocol.md), [태경님 모델 비교](../../EOM_TEAKYOUNG/motion_anomaly_detection/model_comparison), [혜은님 모델링](../../PARK_HYEEUN/motion_anomaly_project), [용준님 모델링](../../KIM_YONGJOON/model/anomaly_detection)

공개 라이브러리는 설치 의존성으로 사용하며 소스를 복제 배포하지 않았습니다. 라이선스: scikit-learn BSD-3-Clause, Transformers Apache-2.0, PyTorch BSD 계열.
'''
(ROOT/'README.md').write_text(readme,encoding='utf-8')
nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'cells':[
{'cell_type':'markdown','metadata':{},'source':['# 한정원 · 공통 움직임 이상 패턴 모델링\n','공유 전처리와 평가 자료를 다운로드한 뒤 아래 경로를 수정하세요. 임상 위험 정답이 아닌 통제 변형 평가입니다. README를 먼저 확인하세요.']},
{'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':["from pathlib import Path\n","DATA=Path('/content/drive/MyDrive/risk_project/results/model_input_preparation/latest')\n","EVALUATION=Path('/content/drive/MyDrive/risk_project/results/evaluation_dataset/latest')\n","OUTPUT=Path('run_output')\n"]},
{'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':["import subprocess,sys\n","subprocess.run([sys.executable,'run_experiment.py','--data',str(DATA),'--evaluation',str(EVALUATION),'--output',str(OUTPUT),'--epochs','15'],check=True)\n"]},
{'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':["import pandas as pd\n","pd.read_csv(OUTPUT/'results/validation_ranking.csv')\n"]},
{'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':["pd.read_csv(OUTPUT/'results/family_metrics.csv')\n"]}]}
(ROOT/'modeling_walkthrough.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=2),encoding='utf-8')
print('Wrote README, figures, notebook')
