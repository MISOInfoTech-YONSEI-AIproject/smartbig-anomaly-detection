# 모델 입력 및 향후 계획

기본 입력은 모션 기반이며 `X.shape = [N, 30, 28]`입니다. 28개는 독립적인 센서 28개라는 뜻이 아니라 원본·파생값·상태 표시를 합친 수입니다. `load_inputs.py`는 값과 결측 마스크를 연결한 `[N,30,56]` 배열도 제공합니다.

| 항목 | 내용 |
|---|---|
| X | 학습 구간 중앙값/IQR 기준으로 변환한 값. 관측값 clipping 없음 |
| feature_mask | 각 특징이 관측/계산 가능하면 True. 결측 및 필터 준비 구간은 False |
| time_mask | 실제 격자 시점이면 True, 오른쪽 padding이면 False |
| y / label_mask | 미확인 정답 -1 / False. 정상 0으로 바꾸지 않음 |
| feature_names | X 마지막 축의 정확한 열 순서 |
| window_metadata.csv.gz | 환자·구간·배열 인덱스 대응. 개인 검토용 |
| scaler.json | 학습 구간에서 구한 중앙값/IQR과 사용 가능한 특징 |

## 28개 특징

- 연속 수치 8개: motion_raw, motion_ma3, motion_ema3, motion_residual_ma3, motion_delta, observation_age_seconds, motion_ma3_observed_run, motion_residual_observed_run.
- 문맥 변화 1개: context_change.
- 이진 상태 2개: occupancy, exit. 기존 표기 매핑은 잠정 가정.
- 자세 13개: 알려진 문자 7종과 의미가 미확인인 숫자 코드 1~6을 별도 범주로 유지. 숫자 코드를 서로 크기가 있는 수치로 사용하지 않음.
- 품질 4개: posture_unmapped, record_present, duplicate_conflict, hampel_candidate. Hampel 판단 불가능은 결측.

`ma3`, `ema3`는 상태 경계에서 계산을 끊습니다. `ma3_observed_run`은 같은 환자의 연속 관측 기준으로 상태 변경을 넘을 수 있습니다. 두 잔차는 각각 원본과 해당 MA의 차이입니다. 주어진 단위·상태 의미를 확인해 필요한 특징만 선택할 수 있습니다.

## 읽기 예시

저장소의 `KIM_YONGJOON/` 폴더에서 실행합니다.

```python
from signal_processing_v3.load_inputs import load_inputs
batch = load_inputs('signal_processing_v3/results_private/model_input/train.npz')
X = batch['sequence_input']   # [N,30,56], 값 + feature_mask
time_mask = batch['time_mask']
# 시퀀스 모델에 X와 time_mask를 전달합니다.
# 정답이 필요한 학습 전에 아래 검사를 사용합니다.
# batch = load_inputs('.../train.npz', require_labels=True)
```

정답 검사에서 오류가 나는 것은 미확인 라벨로 학습하지 않도록 한 동작입니다. 시계열 모델의 attention/loss/pooling에는 time_mask를 반영해야 합니다. 오토인코더를 쓰더라도 결측값 복원 오차를 실제 관측 오차처럼 계산하지 않도록 feature_mask를 반영하세요. 정상 기준 학습은 정상 구간 확인이 선행되어야 합니다.

## 길이와 분할

30개씩 겹치지 않게 나눕니다. 관측률 80% 이상, 연속 결측 최대 2개, 충돌 항목 마스킹 조건을 적용합니다. 마지막 15~29개 구간은 오른쪽 padding을 사용하며 15개 미만은 제외합니다. 전체 기간을 길이만 맞추려고 늘이거나 줄이지 않았습니다.

현재 분할은 전체 경과시간의 70/15/15 구간 및 30분 여유 구간입니다. 환자별 무작위 행 분할이 아니며, 실제 행/구간 비율은 다릅니다. 환자 겹침이 있을 수 있어 새 환자 일반화 평가는 별도 그룹 분할이 필요합니다. 목표가 미래 사건 예측으로 정해지면 예측 지평도 여유 구간과 라벨 연결 규칙에 반영해야 합니다.

숫자적으로 모델이 읽을 수 있다는 것과 충분한 학습 정답이 있다는 것은 다릅니다. 현재는 입력 파이프라인을 검증한 상태이며 사건 시각·라벨·미확인 센서 정의는 데이터 확보 후 확정합니다.

## 향후 모델링 계획

### 먼저 풀 문제

이번 단계의 우선 과제는 게이트웨이와 모션의 연결·누락·중복·상태 변화를 설명하는 것입니다. 모션의 움직임/재실/이탈 패턴을 먼저 검토하고, 장비 로그를 맥락으로 붙입니다. 임상 위험 예측은 데이터 의미와 정답 시점을 확인한 뒤 진행합니다.

### 입력 표 후보

관측 기본 표의 단위는 **환자 + 유효한 장비 배정 구간 + 시각**입니다. 모션에는 장비번호가 없으므로 현재는 환자+시각 수준의 잠정 접합만 가능합니다. 6월 13일 장비 목록은 과거 배정 이력을 대신할 수 없습니다.

| 표 | 한 행의 의미 | 주요 필드 |
|---|---|---|
| observations | 한 환자·장비의 한 관측 시각 | patient_id, device_id, timestamp, c05/c06/c08, raw_unit_text, motion_index, posture, occupancy, exit, quality_flags, source_row_ids |
| device_assignments | 환자·장비 배정의 유효기간 | patient_id, device_id, valid_from, valid_to, 확인 출처 |
| window_features | 시각 t에서 끝나는 과거 구간 | patient_id, device_id, window_start, window_end=t, feature values, coverage, imputed_fraction, input_row_ids |
| label_events | 확인된 사건/평가 구간 | patient_id, target, event_start, event_end, label, provenance, review_state, label_available_at |
| learning_index | 입력과 정답의 연결 근거 | feature_row_id, label_row_id, horizon, split, matching_rule, exclusion_reason |

현재 실행 기본값은 1분 간격 30시점입니다. 5·15·30·60시점을 같은 품질 기준으로 비교했고, 학습 관측값 보존율이 가장 높은 30시점을 유지합니다. [길이 선택 근거](quality_evidence.md)를 참고하세요. 1분 갱신 및 예측 목표에 맞춘 길이 재평가는 모델링 단계의 후보입니다. 입력 구간은 (t-window, t]로 명시하며, 예측 목표가 미래 사건이면 정답 구간은 (t, t+horizon]로 분리합니다. 시각/기간 의미가 정해지기 전에는 자정 판정을 하루 전체 라벨로 늘려 붙이지 않습니다.

### 특징 후보

| 종류 | 후보 | 조건 |
|---|---|---|
| 모션 | 평균·중앙값·변동성·0의 비율·변화량 | 0은 유효 관측. 움직임지수의 정의 확인 |
| 자세·재실 | 범주별 비율·상태 전환 횟수 | 숫자 자세 코드 1~6, 이진 표기 매핑 확인 |
| 부동 | 최대·마지막 값·리셋 횟수 | 단위와 누적/리셋 규칙 확인 |
| 센서 | 채널별 평균·분위수·변동·급변 후보 수 | c05/c06/c08 정의·단위·유효 범위 확인 후 |
| 수집 품질 | 관측 수·결측률·최대 간격·중복 여부·보간 비율 | 운영 중 t까지 알 수 있는 정보만 사용 |
| 장비 맥락 | 과거 고장/주의 이벤트·최근 이벤트 경과 시간 | 환자+장비+시각 및 상태 유효시간 확인 |

환자번호·등록번호·작성자·담당자·순번을 예측 특징으로 사용하지 않습니다. 환자번호는 그룹 분할과 추적에만 씁니다. 기존 점수·등급·통합점수·최고위험은 정답 후보와 같은 정보일 수 있어 입력에서 제외합니다. 아직 단위가 섞여 있는 c06 값을 한 물리량처럼 평균내지 않습니다.

### 정답 후보와 현재 제약

- **판정이력**: 관리자판정+확정 기록만 우선 검토 후보입니다. 시나리오는 별도로 평가하며, 대기·반려는 학습 라벨로 사용하지 않습니다. '확정'은 데이터 내부 상태이지 임상적 진실 보증이 아닙니다.
- **기존 위험평가**: 기존 규칙을 재현하는 별도 과제의 약한 라벨 후보입니다. 실제 위험을 예측했다는 평가와 구분합니다.
- **간호기록**: 확인/확인요망이라는 표현만으로 사건 발생을 확정하지 않습니다. 전문가 검토와 사건 시각이 있어야 합니다.
- **이탈 컬럼**: 같은 시점의 입력 특징과 정답을 동시에 쓰면 답을 그대로 보여주는 문제가 생깁니다. 예측 시점과 사건 판정 시점을 먼저 나눕니다.

현재 판정이력의 시작과 종료는 전부 같은 자정 시각이고, 각 환자에게 하나의 날짜에 5개 위험 항목이 있습니다. 이전의 환자별 시간 범위 겹침 집계는 25건, 관리자판정+확정은 10건이었습니다. v3.2에서는 분할 여유 구간을 제외하고 실제 모션 관측값이 있는 시각까지 확인하여 각각 **20건과 검토 후보 7건**을 얻었습니다. 이는 기준 강화에 따른 차이이며 학습 정답 승인 수는 0건입니다. 자정 판정을 하루 전체 정답으로 확장하지 않습니다. [정답 후보 검증 기준](quality_evidence.md)

### 검증 구조

1. 목표를 '새 환자 일반화' 또는 '기존 환자의 미래 구간 예측' 중 하나로 먼저 정의합니다.
2. 새 환자 평가라면 환자 단위 그룹 분리를 먼저 하고, 동일 장비가 여러 환자에 걸친 경우 장비 중복도 점검합니다. 기존 환자의 미래 예측이라면 시간 순서로 분리합니다.
3. 겹치는 슬라이딩 구간은 분할 경계를 넘지 않게 하고, 최대 입력 창과 예측 지평에 맞춰 경계 여유 구간을 둡니다.
4. 대체값·스케일러·임계값은 학습 구간에서만 추정합니다. 이 EDA의 전체 표본 IQR은 검토용이며 그대로 평가용 탐지 기준으로 재사용하지 않습니다.
5. 현재 선형 보간 실험은 오른쪽 미래 값을 사용합니다. 실시간 모델에는 원본+결측 표시 또는 과거 정보만 쓰는 대체안을 따로 구현합니다. 실제 수신 지연이 있다면 측정 시각뿐 아니라 사용 가능 시각도 제한합니다.
6. 정답이 확인되면 항목별 재현율·정밀도·PR-AUC와 환자당 오경보 수, 사건별 탐지 지연을 검토합니다. 정확도 하나로 비교하지 않습니다. 비율·임계값·지평은 기업과 협의합니다.

### 진행 조건

게이트웨이 공식 헤더와 단위표, 장비 배정 유효기간, 날짜/시간대, 자세 숫자 코드, 판정의 시간 구간과 작성 시점, 시나리오 생성 기준을 확인한 뒤 작은 기준 모델부터 비교합니다. 모델 학습과 비교 평가는 데이터 확보·의미 확인 이후 진행할 예정입니다. 2026-10-30 회의 피드백에 따라 11/13 논문 투고 형태의 중간보고를 준비합니다.

### v2 검토 반영

현재 보간은 관측값 가림 실험에서 0·국소 극값 복원 오차가 커 기본안에서 제외합니다. 향후 입력에는 보존한 관측값, 결측 여부, 유효 관측 이후 경과 시간, 창별 관측률을 우선 제안합니다. 과거 값 대체도 실제 결측 유형과 사건 구간을 포함해 따로 검증해야 합니다.

## v3.1 중복 충돌과 비교용 특징 선택

현재 입력은 학습 4,062 / 검증 936 / 시험 819구간입니다. 충돌 지점도 실제 시점이므로 `time_mask=True`이고, 불일치한 특징만 `feature_mask=False`입니다. `duplicate_conflict`는 1로 남습니다. 합의된 움직임 값은 그대로 쓰되 충돌을 가로지르는 MA/EMA는 만들지 않습니다.

```python
from signal_processing_v3.load_inputs import load_inputs
batch = load_inputs('signal_processing_v3/results_private/model_input/train.npz', profile='compact')
# raw_minimal: 3특징, compact: 8특징, train_nonconstant: 이번 입력은 26특징, full: 28특징
# sequence_input은 선택한 값과 마스크를 합치므로 마지막 차원은 특징 수의 두 배
```

`raw_minimal`은 움직임·관측 경과시간·충돌 표시, `compact`는 여기에 연속 관측 MA3·잔차·상태 변화·재실·이탈을 더합니다. `train_nonconstant`는 채택된 학습 입력에서 전부 결측이거나 항상 관측되는 상수 특징을 제외한 비교안입니다. 값이 일정해도 결측 마스크가 변하는 특징은 보존합니다. 이번에는 `posture_unmapped`, `record_present` 2개가 상수입니다. Hampel은 학습 실제 시점 121,800개 중 129개(0.106%)에서만 계산되어 기본적으로 유용하다고 단정하지 않습니다. 모든 원본 특징은 full과 품질 집계에 남습니다.

비교안은 성능 순위가 아닙니다. 모델링 시 같은 분할·정답·평가 기준으로 비교할 예정이며, 특징 선정은 시험 점수로 조정하지 않습니다.

```python
import pandas as pd
from signal_processing_v3.quality_audit import require_patient_disjoint
metadata = pd.read_csv('signal_processing_v3/results_private/model_input/window_metadata.csv.gz')
require_patient_disjoint(metadata)  # 새 환자 평가 전용: 현재 시간 분할에서는 의도적으로 오류
```

현재 환자 중복은 학습–검증 9 / 학습–시험 0 / 검증–시험 12명입니다. 검사 함수는 중복을 차단할 뿐 재분할하지 않습니다. 새 환자 평가를 선택하면 환자별 분할 후 필터·정규화·구간 생성을 다시 수행해야 합니다. [환자 그룹 분할 근거](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)

## v3.2 시작 상태 및 모델링 단계의 결정

`signals/`의 `*__ma3_support_count`와 `*__ma3_status`는 상태 경계 기준 MA3의 연속 유효 관측 수와 준비 상태입니다. 1~2개는 `warmup_under_3`, 3개 이상은 `ready_3_or_more`, 현재 부적합/결측은 `ineligible_or_missing`입니다. 초기 추정 숫자를 만들거나 원본을 채우지 않으며 기존 28개 특징은 유지합니다.

**환자별 재분할은 모델링과 함께 진행할 예정입니다.** 이번에는 기존 시간 분할을 유지합니다. 정답 의미·예측 시점·새 환자 평가 여부를 정한 뒤 분할 기준을 선택하고 필요 시 필터와 정규화를 다시 실행합니다.
