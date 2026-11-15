# 모델링 상세

[README로 돌아가기](../README.md)

## 학습·검증 자료

| 분할 | 행 수 | 환자 수 | 30시점 구간 수 | 용도 |
| --- | ---: | ---: | ---: | --- |
| Train | 126,000 | 700 | 4,200 | 원본으로 모델 학습, 중앙값 대체와 시계열 표준화 기준 계산 |
| Validation | 27,000 | 150 | 900 | 기존 검증 자료의 원본·변형 324쌍으로 모델 비교 및 임계값 선택 |
| Test | 27,000 | 150 | 900 | 팀에서 모델과 임계값을 확정한 뒤 최종 평가 |

기존 분할을 유지했다. 환자·장비·분할 그룹 ID의 분할 간 중복은 확인된 값 기준 0개다. 장비 ID가 결측인 행은 365개다. 같은 분할·환자·관측 구간에서 1분 간격으로 이어지는 기록을 겹치지 않는 30시점으로 묶었다. 시간 행이 이어져도 센서값이 무효인 시점은 구간 안에 남는다. [분할 중복 집계](../results/data_characteristics/latest/split_overlap_summary.csv) · [유효 연속 구간 집계](../results/data_characteristics/latest/valid_motion_run_summary.csv)

## 입력 특징

### 시점별 특징과 유효 마스크

- 움직임지수 `motion_index`, 3시점 이동평균 `motion_ma3`, 이동평균 대비 잔차 `motion_residual_ma3`, 직전 시점 대비 차분 `motion_delta1` 사용
- 통합 CSV의 기존 값과 유효 마스크 활용. Train의 움직임지수는 충돌이 있거나 유효하지 않은 관측을 제외하며, 시점별 파생변수는 특징 마스크·유한값·움직임지수 유효 조건 적용
- Train 유효값의 평균·표준편차로 표준화. 표준화한 배열의 무효 위치는 0으로 채우고 유효 마스크로 구분
- 공통 유효 시점의 기존 MA3·잔차·차분은 재계산값과 일치. 재계산만으로는 기존 마스크의 적용 범위를 모두 확인하기 어려워 저장된 마스크 활용

[학습 시계열 표준화 기준](../results/model_training/latest/sequence_feature_train_scaling.csv) · [기존 특징 계산식 점검](../results/feature_review/latest/existing_motion_feature_check.csv)

### 30시점 구간 특징

| 특징 | 계산 |
| --- | --- |
| `motion_mean`, `motion_median`, `motion_max` | 유효 움직임지수의 평균·중앙값·최댓값 |
| `motion_std`, `motion_iqr` | 모집단 표준편차와 75·25 백분위수의 차이 |
| `max_positive_delta` | 구간 내부의 유효 인접 차분 중 최대 상승폭. 유효 차분에 상승이 없으면 0 |
| `motion_level_shift` | 앞뒤 5시점이 모두 유효한 경계마다 중앙값 차이를 구하고 절댓값이 가장 큰 차이를 부호와 함께 기록 |
| `motion_integral` | 두 끝점이 모두 유효한 1분 간격의 사다리꼴 면적 합계. 계산 가능한 간격이 없으면 결측 |

수준 변화의 결측은 Train 368개, Validation 44개였다. 구간 특징의 결측은 Train 변수별 중앙값으로 대체했다. 누적 움직임지수와 평균의 Train 스피어만 순위 상관은 0.97이었다. 적분에 사용한 유효 간격 수는 계산 범위를 확인하기 위해 별도로 기록했다.

[구간 특징 CSV](../results/feature_review/latest/motion_window_features.csv) · [학습 구간 특징 요약](../results/feature_review/latest/window_feature_review_summary.csv) · [학습 중앙값](../results/model_training/latest/window_feature_train_medians.csv)

## 모델별 점수

| 방법 | 입력 | 학습·채점 |
| --- | --- | --- |
| 규칙 기반 | 표준화한 30시점 × 4개 값과 유효 마스크 | Train 표준화 기준 사용. 검증 구간의 유효값 중 절댓값 최댓값 |
| Isolation Forest | 구간 특징 8개 | 원본 Train으로 나무 200개 학습. `score_samples`에 음수를 붙여 점수 방향 통일 |
| LOF | 구간 특징 8개 | 학습 구간으로 표준화. 이웃 20개, `novelty=True` 설정으로 새 구간 평가. `score_samples`에 음수를 붙여 점수 방향 통일 |
| Conv1D Autoencoder | 표준화한 30시점 × 4개 값과 유효 마스크 | 매 다섯 시점마다 한 시점을 가림. 검증에서 가리는 위치를 다섯 번 바꿔 가린 유효값의 평균 제곱 복원 오차 계산 |
| PatchTST | 표준화한 30시점 × 4개 값과 관측 여부 채널 | 5시점 패치 6개 중 한 패치를 가림. 검증에서 모든 패치를 한 번씩 가려 유효값의 평균 제곱 복원 오차 계산 |

두 복원 모델은 원본 Train에서 CPU로 15회 학습했고 배치 크기는 128이었다. 각 검증 구간의 이상 점수는 1개이며 큰 값일수록 더 특이한 구간으로 판정한다. [실험 설정 JSON](../results/model_and_evaluation_design/latest/experiment_config.json)

## 통제 변형과 임계값

- 평가 표본은 같은 센서 구간의 원본과 변형본을 한 쌍으로 구성했다. 실험 라벨은 원본 0, 변형본 1이다. 변형은 유효한 움직임지수 위치에 적용하며 원본·변형본 모두 같은 구간 특징 계산식을 적용한다.
- 노트북에서 `isolated_spike`의 표시 이름은 ‘단일 급증’이다. 검증 자료 생성 시 한 시점의 값에 변화량을 더하거나 빼므로 감소 방향 사례도 포함된다. 수준 변화는 이어진 위치의 값을 이동시키고, 변동 폭 증가는 구간 내 값의 퍼짐을 키운다.
- 주 평가의 원본 285개와 변형본 285개 점수에서 관측된 모든 고유 점수와 경보가 0건인 경계를 후보로 비교했다. `점수 ≥ 임계값`에 경보를 표시하고, 오탐률과 미탐률 중 큰 값을 최소화했다. 동률에서는 미탐률이 낮은 값, 다시 동률이면 높은 임계값을 골랐다.
- 점수 상승률은 변형본의 점수가 원본보다 높은 쌍의 비율이다. 경보 여부는 방법별 임계값을 적용해 따로 평가했다.

[통합 검증 점수](../results/model_comparison/latest/validation_scores_combined.csv) · [방법별 임계값](../results/model_comparison/latest/validation_thresholds.csv)
