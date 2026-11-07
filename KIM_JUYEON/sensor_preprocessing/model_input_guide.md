# 모델 입력 배열 및 정규화 안내

## 1. 작업 범위

- 실행 노트북: [model_input_preparation.ipynb](model_input_preparation.ipynb)
- 입력: 이전 입력 점검 단계의 행 단위 데이터·30시점 후보·설정
- 기존 환자·장비·분할 그룹·학습/검증/평가 분할 유지
- 기존 입력 변수 13개와 관련 마스크 사용, 신규 필터·게이트웨이 제외
- 자동 검사 → 후보 선택 → Train 기준 표준화 → 배열 생성 → 저장 및 다시 읽기 검사
- 저장 위치: `results/model_input_preparation/latest/`
- 원래 데이터와 전체 후보 보존, 배열 생성 대상만 별도 선택

## 2. 자동 검사

| 검사 항목 | 결과 |
|---|---|
| 마스크 0·1 형식 및 마스크 1인 값의 수치 유효성 | 통과 |
| 충돌 항목의 관련 마스크 0 처리 | 통과 |
| 환자 1,000명의 분할 간 중복 | 0건 |
| 알려진 관측 장비 985개의 분할 간 중복 | 0건 |
| 분할 그룹 985개의 분할 간 중복 | 0건 |
| 전체 자동 검사 | 42개 통과, 위반 0건 |

- 장비 식별자 결측 365행: 장비 중복 검사에서 제외하고 별도 집계
- 충돌 검사 범위: 움직임지수·부동시간·재실·이탈·자세
- 자세 원값 충돌은 자세 변수 6개의 마스크와 연결하여 검사
- 전체 움직임 충돌을 이유로 모든 변수의 마스크 0을 요구하지 않음
- 부동시간 충돌 사례 0건: 해당 항목의 실제 충돌 처리 사례는 없음
- 위반 발생 시 이후 단계 진행 중단

## 3. 배열 생성 대상

- 선택 기준: `criterion_2_passed`
- 30시점 중 유효 움직임값 24시점 이상, 연속 무효 최대 2시점
- 이번 배열 생성용 설정으로 사용, 최적 기준의 확정은 후속 작업
- 움직임 관련 충돌이 있는 후보도 포함 가능, 충돌한 입력 항목은 기존 마스크로 구분
- 환자·분할·기존 구간·입력 구간·시간 연속성과 원래 행 연결 확인
- 후보 간 원래 입력 행의 중복 없음

| 분할 | 전체 후보 | 배열 생성 후보 | 미선택 후보 | 입력 배열 크기 |
|---|---:|---:|---:|---|
| Train | 4,200 | 4,106 | 94 | (4106, 30, 13) |
| Validation | 900 | 865 | 35 | (865, 30, 13) |
| Test | 900 | 877 | 23 | (877, 30, 13) |
| 전체 | 6,000 | 5,848 | 152 | 분할별 별도 저장 |

- 미선택 후보도 이전 단계의 `window_metadata.csv`에 보존
- 기존 MA3 계산에 사용된 과거 기록은 후보 경계를 넘을 수 있음
- 후보 입력 행의 비중복과 이동평균 계산용 과거 기록의 공유를 구분

## 4. 정규화 기준

| 구분 | 적용 방식 |
|---|---|
| 연속형 변수 5개 | Train 평균을 빼고 Train 표준편차로 나누는 표준화 |
| 대상 | motion_index, motion_ma3, motion_residual_ma3, motion_delta1, immobility_raw |
| 이진 변수 8개 | 재실·이탈·자세의 유효한 0·1 유지 |
| 기준 계산 자료 | 선택한 Train 후보의 중복 없는 원래 행 123,180개 |
| 변수별 계산 대상 | 해당 마스크가 1이고 유한한 수치인 값 |
| 표준편차 | ddof=0, 표준편차 0이면 나눗값 1 사용 |
| Validation·Test | 저장된 Train 기준으로 변환, 기준 계산에서는 제외 |
| 무효 위치 | 표준화 단계에서는 결측 유지, 배열 생성 단계에서만 0 저장 |

- 변수별 Train 유효값 수는 서로 다름
- 무효 위치의 대체값 0은 정규화 기준 계산에서 제외
- 유효한 값도 표준화 결과가 0일 수 있으므로 값만으로 결측 판단 금지
- `normalization_config.json`의 `missing_values_filled=false`는 정규화 단계 기준
- 최종 배열의 무효 위치 0 처리는 `array_config.json`에 기록

## 5. 배열 명세

| 항목 | 크기 | 자료형 | 내용 |
|---|---|---|---|
| X | 후보 수 × 30 × 13 | float32 | 변환한 입력값, 무효 위치 0 |
| feature_mask | 후보 수 × 30 × 13 | bool | True는 유효값, False는 무효값 |
| y | 후보 수 | int8 | 미확정 표시 -1 |
| label_mask | 후보 수 | bool | 모두 False, 사용 가능한 정답 없음 |
| window_ids | 후보 수 | 문자열 | 배열별 후보 식별자 |
| row_ids | 후보 수 × 30 | 문자열 | 시점별 원래 행 식별자 |
| timestamps | 후보 수 × 30 | 문자열 | 시간대가 포함된 ISO 형식 기록 시각 |
| feature_names | 13 | 문자열 | 입력 변수의 실제 저장 순서 |

- 축 순서: 후보 → 시점 → 변수
- 시점 순서: 과거부터 현재 방향
- 입력값 사용 시 `feature_mask` 함께 반영
- `y=-1`은 위험 등급이나 정상 라벨이 아닌 미확정 표시
- 현재 배열만으로 정답이 필요한 위험 분류 학습·성능 평가 진행 불가

## 6. 저장 파일

- 아래 파일은 모두 `results/model_input_preparation/latest/`에 저장
- 재실행 시 같은 이름의 파일 덮어쓰기

| 구분 | 파일 | 내용 |
|---|---|---|
| 자동 검사 | automatic_checks.csv | 검사 대상·위반 수·통과 여부 |
| 자동 검사 | row_violation_details.csv | 행 단위 위반 내역, 현재 0건 |
| 자동 검사 | split_membership.csv | 식별자별 포함 분할 |
| 자동 검사 | split_overlap_details.csv | 분할 간 중복 식별자, 현재 0건 |
| 자동 검사 | excluded_identifier_summary.csv | 식별자 검사 제외 행 수 |
| 후보 선택 | selected_windows.csv | 선택 후보와 선택 순서 |
| 후보 선택 | selected_window_rows.csv | 후보·시점 순서·원래 행 연결 |
| 후보 선택 | selection_summary.csv | 분할별 전체·선택·미선택 수 |
| 후보 선택 | selection_config.json | 배열 생성 대상 선택 기준 |
| 정규화 | normalization_parameters.csv | 변수별 Train 기준값 |
| 정규화 | normalization_fit_rows.csv | 기준 계산 대상 Train 행 목록 |
| 정규화 | normalization_config.json | 처리 방식·기준값·변수 순서 |
| 배열 | train_arrays.npz, validation_arrays.npz, test_arrays.npz | 분할별 입력값·마스크·연결 정보 |
| 후보 정보 | train_windows.csv, validation_windows.csv, test_windows.csv | 분할별 배열 순서에 대응하는 후보 정보 |
| 배열 설정 | array_config.json | 배열 크기·자료형·변수 순서·라벨 상태 |
| 검증 | array_checks.csv | 저장 전 배열 검사, 36개 통과 |
| 요약 | array_summary.csv | 분할별 배열 크기·유효값 비율·라벨 수 |
| 검증 | array_reload_checks.csv | 저장 후 다시 읽기 검사, 세 분할 모두 통과 |

## 7. 불러오기

```python
from pathlib import Path
import numpy as np
import pandas as pd

result_dir = Path(
    "/content/drive/MyDrive/risk_project/results/"
    "model_input_preparation/latest"
)

with np.load(result_dir / "train_arrays.npz", allow_pickle=False) as data:
    X = data["X"]
    feature_mask = data["feature_mask"]
    y = data["y"]
    label_mask = data["label_mask"]
    window_ids = data["window_ids"]
    feature_names = data["feature_names"]

windows = pd.read_csv(result_dir / "train_windows.csv")
assert np.array_equal(windows["window_id"].astype(str), window_ids)
```

- `X[i]`와 `feature_mask[i]`: 동일 후보의 입력값과 유효 위치
- `train_windows.csv`의 `array_index=i`: 해당 배열의 환자·구간·시각 정보
- Validation·Test도 해당 분할의 NPZ·CSV를 같은 방식으로 사용
- 저장 배열은 이미 변환된 값이므로 다시 표준화하지 않음

## 8. 확인 결과 및 남은 작업

- 저장된 노트북 오류 출력 0건
- 저장된 자동 검사 42개·배열 검사 36개·다시 읽기 검사 3개 모두 통과
- 별도 대조 결과: 제공된 통합본과 배열의 원래 행·시각·마스크 대응 및 변환값 일치
- 별도 대조 결과: 저장된 정규화 기준이 선택된 Train 유효값의 평균·표준편차와 일치
- 별도 대조 결과: 표준화한 Train 유효값의 평균 약 0, 표준편차 약 1
- 위 대조는 산출물 확인이며 코랩 노트북 전체 재실행 검증과 구분
- 후속 작업: 최종 후보 기준·입력 변수 확정, 모델의 마스크 반영 방식 결정, 위험 라벨 확정 및 모델 학습
