# 한정원 · 공통 전처리 기반 움직임 이상 패턴 모델링

공통 전처리와 주연님의 공유 평가 자료로 **규칙 기준선, LOF, Isolation Forest, PCA, 1D CNN, Hugging Face PatchTST**를 실제 학습·비교했습니다. **검증 AP 기준 후보는 LOF(이웃 20개)**입니다. 원본 위험 라벨이 미확정이므로 실제 환자 위험 분류 모델을 선정한 결과는 아닙니다.

![검증 비교](figures/validation_comparison.png)

## 결과를 먼저 보면

| 모델 | 검증 AP | 검증 F1 평균 | 설정 |
|---|---:|---:|---|
| LOF | 0.6377 | 0.5880 | 20 |
| PCA | 0.6026 | 0.5659 | 0.95 |
| CNN1D | 0.5702 ± 0.0007 | 0.5811 | 16 |
| PatchTST | 0.5673 ± 0.0009 | 0.5821 | 16 |
| IsolationForest | 0.5319 ± 0.0051 | 0.5408 | 256 |
| Rule | 0.5135 | 0.5263 | 0 |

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

| 모델 | Test AP | Test F1 | 변형 검출률 | 짝 원본 경보 비율 |
|---|---:|---:|---:|---:|
| LOF | 0.5932 | 0.5594 | 56.14% | 44.56% |
| PCA | 0.5943 | 0.5796 | 60.70% | 48.77% |
| CNN1D | 0.5590 | 0.5754 | 58.25% | 44.21% |
| PatchTST | 0.5580 | 0.5866 | 60.00% | 44.56% |
| IsolationForest | 0.5189 | 0.5070 | 50.88% | 49.82% |
| Rule | 0.5112 | 0.4939 | 49.47% | 50.88% |

이 표는 각 모델에서 Validation으로 고른 설정의 **고정 seed 17** 결과입니다. 확률적 모델의 검증 시드 평균과 다릅니다. Test의 기존 예측 실험 사용 이력이 있어 새 독립 최종평가라고 제시하지 않습니다. PCA의 Test AP·F1이 LOF보다 높아도 Test를 보고 모델을 다시 선택하지 않았습니다.

선정 LOF의 주 평가: 변형 285개 중 **160개 검출·125개 미검출**, 짝 원본 285개 중 **127개 경보**입니다. AP 0.5932, F1 0.5594, 변형 검출률 56.14%, 짝 원본 경보 비율 44.56%입니다. **미변형 원본이 정상 확정 자료가 아니므로 이 경보를 실제 임상 오탐이라고 해석하지 않습니다.** 현재 경보 부담과 미검출이 커 현장 운영에 바로 채택할 수준이라고 주장하지 않습니다.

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
python inference.py --model run_output/LOCAL_ONLY/models/LOF_20_17.joblib --input /path/to/test_arrays.npz --threshold 1.049332347130409 --index 0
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
