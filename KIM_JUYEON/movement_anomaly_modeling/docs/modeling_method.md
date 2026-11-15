# 모델링 상세

[README로 돌아가기](../README.md)

## 학습·검증 자료

| 분할 | 행 수 | 환자 수 | 30시점 구간 수 | 용도 |
| --- | ---: | ---: | ---: | --- |
| Train | 126,000 | 700 | 4,200 | 원본 구간으로 모델 학습, 결측 대체용 중앙값과 시계열 표준화 기준 계산 |
| Validation | 27,000 | 150 | 900 | 검증 자료의 원본·변형 324쌍으로 모델 비교 및 임계값 선택 |
| Test | 27,000 | 150 | 900 | 팀 공통 모델과 임계값 확정 후 최종 평가 |

- 기존 데이터 분할 유지
- 값이 확인된 환자·장비·분할 그룹 ID의 분할 간 중복 0건. 장비 ID 결측 365행
- 같은 분할·환자·관측 구간 안에서 1분 간격으로 이어지는 기록을 겹치지 않게 30시점씩 묶음
- 시간 간격이 이어지면 센서값이 무효인 시점도 구간에 포함하고, 값의 유효 여부는 마스크로 구분

[분할 중복 집계](../results/data_characteristics/latest/split_overlap_summary.csv) · [유효 연속 구간 집계](../results/data_characteristics/latest/valid_motion_run_summary.csv)

## 입력 특징

### 시점별 특징과 유효 마스크

- 움직임지수 `motion_index`, 3시점 이동평균 `motion_ma3`, 이동평균 대비 잔차 `motion_residual_ma3`, 직전 시점 대비 차분 `motion_delta1` 사용
- 통합 CSV에 저장된 특징값과 유효 마스크 사용. Train의 움직임지수는 충돌이 있거나 무효인 관측 제외
- 시점별 파생 특징은 해당 특징의 마스크와 움직임지수의 유효 조건을 모두 충족하고, 값이 유한한 시점만 사용
- Train 유효값의 평균과 표준편차로 표준화. 표준화한 배열의 무효 위치는 0으로 채우고 유효 마스크로 구분
- 기존 값과 재계산값이 모두 유효한 시점에서 MA3·잔차·차분이 일치함을 확인. 기존 마스크의 적용 범위를 유지하기 위해 통합 CSV에 저장된 마스크 사용

[학습 시계열 표준화 기준](../results/model_training/latest/sequence_feature_train_scaling.csv) · [기존 특징 계산식 점검](../results/feature_review/latest/existing_motion_feature_check.csv)

### 30시점 구간 특징

| 특징 | 계산 방법 |
| --- | --- |
| `motion_mean`, `motion_median`, `motion_max` | 유효한 움직임지수의 평균·중앙값·최댓값 |
| `motion_std`, `motion_iqr` | 유효한 움직임지수의 모집단 표준편차와 사분위 범위(75백분위수 − 25백분위수) |
| `max_positive_delta` | 구간 내 유효한 인접 차분 중 최대 상승폭. 유효한 차분에 상승이 없으면 0 |
| `motion_level_shift` | 앞뒤 5시점이 모두 유효한 경계마다 앞뒤 중앙값의 차이 계산. 절댓값이 가장 큰 차이를 부호와 함께 기록 |
| `motion_integral` | 양쪽 값이 모두 유효한 1분 간격의 사다리꼴 면적 합계. 계산 가능한 간격이 없으면 결측 처리 |

- 수준 변화 결측 구간 수는 Train 368개, Validation 44개
- 구간 특징의 결측값은 Train에서 계산한 특징별 중앙값으로 대체
- Train에서 누적 움직임지수와 평균 움직임지수의 스피어만 순위 상관계수는 0.97
- 누적 움직임지수의 계산 범위를 확인할 수 있도록 적분에 사용한 유효 1분 간격 수를 별도 기록

[구간 특징 CSV](../results/feature_review/latest/motion_window_features.csv) · [학습 구간 특징 요약](../results/feature_review/latest/window_feature_review_summary.csv) · [학습 중앙값](../results/model_training/latest/window_feature_train_medians.csv)

## 모델별 점수

| 방법 | 입력 | 학습 및 점수 산출 방식 |
| --- | --- | --- |
| 규칙 기반 | 표준화한 30시점 × 4개 특징과 유효 마스크 | Train 기준으로 표준화한 뒤, 검증 구간의 유효값 중 절댓값이 가장 큰 값을 점수로 사용 |
| Isolation Forest | 구간 특징 8개 | 원본 Train으로 트리 200개 학습. `score_samples`의 반환값에 `-1`을 곱해 이상 점수 산출 |
| LOF | 구간 특징 8개 | Train 기준으로 표준화. 이웃 20개와 `novelty=True` 설정으로 새 구간 평가. `score_samples`의 반환값에 `-1`을 곱해 이상 점수 산출 |
| Conv1D Autoencoder | 표준화한 30시점 × 4개 특징과 유효 마스크 | 5시점마다 한 시점을 가려 복원. 검증에서는 가리는 위치를 다섯 번 바꿔, 가려진 유효값의 평균 제곱 복원 오차 산출 |
| PatchTST | 표준화한 30시점 × 4개 특징과 관측 여부 채널 | 5시점씩 묶은 패치 6개 중 하나를 가려 복원. 검증에서는 각 패치를 한 번씩 가려, 가려진 유효값의 평균 제곱 복원 오차 산출 |

- 두 복원 모델 모두 원본 Train으로 CPU에서 15에폭 학습. 배치 크기는 128
- 검증 구간마다 이상 점수 1개 산출. 값이 클수록 움직임 패턴이 더 특이한 구간으로 해석

[실험 설정 JSON](../results/model_and_evaluation_design/latest/experiment_config.json)

## 통제 변형과 임계값

- 같은 센서 구간의 원본과 변형본을 한 쌍으로 구성. 실험 라벨은 원본 `0`, 변형본 `1`로 지정
- 유효한 움직임지수에만 변형을 적용하고, 원본과 변형본에 동일한 구간 특징 계산식 적용
- `isolated_spike`의 노트북 표시 이름은 ‘단일 급증’. 한 시점의 값에 변화량을 더하거나 빼므로 감소 방향 사례도 포함
- 수준 변화는 연속된 시점의 값을 이동시키고, 변동 폭 증가는 구간 내 값의 퍼짐을 키우는 방식으로 적용
- 주 평가의 원본 285개와 변형본 285개에서 나온 서로 다른 점수와 경보가 0건이 되는 경계를 임계값 후보로 비교
- `이상 점수 ≥ 임계값`이면 경보로 판정. 오탐률과 미탐률 중 더 큰 값이 가장 낮아지는 임계값 선택
- 동률이면 미탐률이 낮은 임계값을 우선 선택. 미탐률도 같으면 더 높은 임계값 선택
- 점수 상승률은 변형본 점수가 원본 점수보다 높은 쌍의 비율. 경보 여부는 방법별 임계값을 적용해 별도로 집계

[통합 검증 점수](../results/model_comparison/latest/validation_scores_combined.csv) · [방법별 임계값](../results/model_comparison/latest/validation_thresholds.csv)
