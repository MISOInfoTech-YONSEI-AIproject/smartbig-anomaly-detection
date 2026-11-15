# 움직임 패턴 이상 탐지 모델링

- 환자 센서에서 1분 간격으로 기록한 움직임을 30개씩 묶고, 각 구간의 움직임 패턴이 얼마나 특이한지 점수로 산출
- 통합 데이터의 위험 라벨이 모두 미확정(`-1`)이므로, 학습이 필요한 모델은 원본 학습 데이터로 학습
- 검증에서는 같은 구간의 원본과 일부 값을 일정한 규칙에 따라 바꾼 기록을 짝지어, 다섯 가지 방법이 변화를 얼마나 잘 탐지하는지 비교

## 모델링 과정

| 순서 | 노트북 | 수행 내용 |
| --- | --- | --- |
| 1 | [데이터 특성 확인](notebooks/data_characteristics.ipynb) | 180,000행·145열, 환자 1,000명의 분할과 라벨 상태 확인. 시간 간격, 움직임 유효 구간, 분할 간 ID 중복 점검 |
| 2 | [파생변수 검토](notebooks/feature_review.ipynb) | 겹치지 않는 30시점 구간 생성. 평균·중앙값·최댓값·표준편차·사분위 범위·최대 상승폭·수준 변화·누적 움직임지수 검토 |
| 3 | [모델과 평가 설계](notebooks/model_and_evaluation_design.ipynb) | 모델별 입력, 학습·검증 용도, 주 평가 유형과 임계값 선택 기준 저장 |
| 4 | [모델 학습과 검증 점수](notebooks/model_training.ipynb) | 원본 Train 4,200구간 사용. 동일한 Validation 324쌍에 대해 구간별 점수 산출. LOF 특징 추가 실험 포함 |
| 5 | [모델 비교](notebooks/model_comparison.ipynb) | 방법별 임계값 선택, 변형 유형별 오탐·미탐 집계, 원본·변형 쌍과 PatchTST 사례 파형 확인 |

### 입력 특징 시각화

**시점별 움직임 특징 분포**
- 움직임지수는 0 근처에서 가장 많이 관측됐으며, 값이 커질수록 관측 수가 대체로 감소
- 3시점 이동평균(MA3)도 낮은 값에 주로 분포했으며, 0.1~0.15 부근에서 관측 수가 가장 많음
- 잔차와 차분은 모두 0 근처에 집중. 최근 3시점 평균과의 차이 또는 직전 시점과의 차이가 작은 관측이 많았음을 확인

![학습 분할의 시점별 움직임 특징 4개 분포](results/data_characteristics/latest/motion_feature_distributions.png)

**30시점 구간 특징의 순위 상관** 
- 움직임 평균과 누적 움직임지수의 스피어만 상관계수는 0.97로, 평균이 높은 구간에서 누적값도 높은 경향
- 변수별 분포와 유효 구간 수는 별도 결과에 정리 [구간 특징 분포](results/feature_review/latest/window_feature_distributions.png) · [상관계수 CSV](results/feature_review/latest/window_feature_correlations.csv)

![30시점 구간 특징 8개의 스피어만 순위 상관](results/feature_review/latest/window_feature_correlations.png)

- **검증 후보는 기존 8개 특징 LOF** 주 평가에서 오탐률 41.40%, 미탐률 **41.05%**로, 두 오류율 중 큰 값이 다섯 방법 가운데 가장 낮음
- 팀 공통 모델과 임계값 확정 후 Test 평가 진행

## 후보 모델과 검증 결과

- 단일 급증 144쌍과 수준 변화 141쌍을 주 평가에 사용
- 변동 폭 증가 39쌍에는 주 평가에서 정한 임계값을 적용해 별도 집계
- 이상 점수가 임계값 이상인 구간을 경보로 판정
- 오탐률과 미탐률 중 더 큰 값이 가장 낮아지는 지점을 방법별 임계값으로 선택
![다섯 방법의 주 평가 오탐률과 미탐률 비교](results/model_comparison/latest/validation_model_error_rates.png)

| 방법 | 구간 점수 | 오탐률 | 미탐률 | 두 오류율 중 큰 값 |
| --- | --- | ---: | ---: | ---: |
| 규칙 기반 기준선 | 유효한 표준화 값의 절댓값 최댓값 | 43.86% | 43.86% | 43.86% |
| Isolation Forest | 8개 특징을 이용한 트리 기반 이상 점수 | 44.21% | 45.61% | 45.61% |
| **LOF** | **8개 특징을 이용한 학습 이웃 20개 기준 국소 밀도 점수** | **41.40%** | **41.05%** | **41.40%** |
| Conv1D Autoencoder | 가린 시점의 평균 제곱 복원 오차 | 47.72% | 47.37% | 47.72% |
| PatchTST | 가린 5시점 패치의 평균 제곱 복원 오차 | 43.16% | 43.16% | 43.16% |

- 방법별 임계값의 정확한 수치와 변형 유형별 검증 결과는 CSV에서 확인. [방법별 임계값 CSV](results/model_comparison/latest/validation_thresholds.csv)·[변형별 검증 지표 CSV](results/model_comparison/latest/validation_metrics_by_transformation.csv)

### LOF 특징 추가 실험

앞뒤 관측값의 평균에서 벗어난 정도가 큰 시점 최대 3개의 편차를 평균해 9번째 특징으로 추가했다. 주 평가 전체에서 오탐과 미탐이 소폭 줄었고, 단일 급증 미탐은 2건 늘었다. 단일 급증 미탐을 줄이려던 실험 목적에 따라 9개 특징 LOF는 추가 실험으로 기록했다.

![8개와 9개 특징 LOF의 검증 오류율 비교](results/model_comparison/latest/lof_feature_error_rates.png)

| 평가 범위 | 원본·변형 쌍 수 | 오탐 건수 · 8개 → 9개 특징 | 미탐 건수 · 8개 → 9개 특징 |
| --- | ---: | ---: | ---: |
| 주 평가 전체 | 285 | 118 → 114 | 117 → 115 |
| 단일 급증 | 144 | 62 → 60 | **59 → 61** |
| 수준 변화 | 141 | 56 → 54 | 58 → 54 |

[LOF 특징 비교 CSV](results/model_comparison/latest/lof_feature_comparison.csv)

### PatchTST 단일 급증 사례

단일 급증 144쌍 중 113쌍(78.47%)에서 변형 후 점수가 올랐다. 그중 61쌍은 변형본 점수가 임계값 아래에 머물렀다. 그림의 위 두 사례는 점수가 상승한 미탐이고, 아래 사례는 변형본에만 경보가 발생한 경우다.

![PatchTST 단일 급증 검증 파형 3쌍](results/model_comparison/latest/patchtst_spike_case_waveforms.png)

## 해석 범위와 한계

- 실험 라벨은 원본과 인위적으로 변형한 복사본을 구분한다. 오탐은 원본에 발생한 경보, 미탐은 변형본에 발생하지 않은 경보다. 원본에도 특이 움직임이 포함될 수 있어, 이 수치로 실제 환자 위험 탐지 성능을 판단할 수 없다.
- 기존 LOF도 주 평가에서 원본과 변형본 각각 약 40%를 잘못 판정했다. 유형별 강점이 달라, 통합 결과만으로 모델의 반응을 해석하기 어렵다.
- 구간 요약값은 변화가 발생한 시점과 순서를 압축한다. 누적 움직임지수는 관측이 유효했던 시간의 영향을 함께 받는다. 복원 기반 점수는 30시점의 유효 위치에서 오차를 평균하므로 짧은 국소 변화의 영향이 작아질 수 있다.
- 현재 수치는 임계값과 후보를 선택한 Validation 결과다. Test 성능과 실시간 추론은 평가 전 단계다.

## 실행과 결과 확인

| 자료 | 내용 |
| --- | --- |
| [모델링 상세](docs/modeling_method.md) | 분할, 특징 계산, 모델별 점수, 통제 변형의 평가 기준 |
| [검증 결과 해석](docs/validation_analysis.md) | 후보 선정 근거, LOF 추가 실험, PatchTST 사례와 평가 한계 |
| [Colab 실행 안내](docs/colab_run.md) | 실제 Drive 경로, 별도 입력 파일, 실행 순서 |
| [학습 구간 예시 파형](results/data_characteristics/latest/motion_waveform_example.png) | 움직임지수와 시점별 파생 특징의 실제 학습 구간 예시 |

저장된 결과는 이 폴더의 `results/<단계>/latest/`에 있다. 표와 그림은 GitHub에서 바로 읽을 수 있다. Colab에서 다시 실행하려면 별도 입력인 통합 CSV와 검증 CSV·NPZ를 [실행 안내](docs/colab_run.md)에 적힌 경로에 둔다.
