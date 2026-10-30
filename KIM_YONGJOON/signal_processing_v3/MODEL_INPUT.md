# 모델 입력 사용법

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

```python
from load_inputs import load_inputs
batch = load_inputs('results_private/model_input/train.npz')
X = batch['sequence_input']   # [N,30,56], 값 + feature_mask
time_mask = batch['time_mask']
# 시퀀스 모델에 X와 time_mask를 전달합니다.
# 정답이 필요한 학습 전에 아래 검사를 사용합니다.
# batch = load_inputs('.../train.npz', require_labels=True)
```

정답 검사에서 오류가 나는 것은 미확인 라벨로 학습하지 않도록 한 동작입니다. 시계열 모델의 attention/loss/pooling에는 time_mask를 반영해야 합니다. 오토인코더를 쓰더라도 결측값 복원 오차를 실제 관측 오차처럼 계산하지 않도록 feature_mask를 반영하세요. 정상 기준 학습은 정상 구간 확인이 선행되어야 합니다.

## 길이와 분할

30개씩 겹치지 않게 나눕니다. 관측률 80% 이상, 연속 결측 최대 2개, 중복 충돌 없음 조건을 적용합니다. 마지막 15~29개 구간은 오른쪽 padding을 사용하며 15개 미만은 제외합니다. 전체 기간을 길이만 맞추려고 늘이거나 줄이지 않았습니다.

현재 분할은 전체 경과시간의 70/15/15 구간 및 30분 여유 구간입니다. 환자별 무작위 행 분할이 아니며, 실제 행/구간 비율은 다릅니다. 환자 겹침이 있을 수 있어 새 환자 일반화 평가는 별도 그룹 분할이 필요합니다. 목표가 미래 사건 예측으로 정해지면 예측 지평도 여유 구간과 라벨 연결 규칙에 반영해야 합니다.

숫자적으로 모델이 읽을 수 있다는 것과 충분한 학습 정답이 있다는 것은 다릅니다. 현재는 입력 파이프라인을 검증한 상태이며 사건 시각·라벨·미확인 센서 정의는 데이터 확보 후 확정합니다.
