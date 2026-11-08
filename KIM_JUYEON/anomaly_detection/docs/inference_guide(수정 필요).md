# 추론 사용 안내(수정 필요)

- 상위 문서: [README](../README.md)
- 구현 범위: 파생 변수 계산 완료·표준화 전 구간 배열에서 점수·경보 산출
- 현재 상태: Autoencoder 잠정 선택·높은 오탐률 개선 필요

## 1. 필요한 파일과 환경

| 파일 | 용도 |
| --- | --- |
| [movement_inference.py](../../results/inference_pipeline/latest/movement_inference.py) | 모델 구조·표준화·추론 함수 |
| [inference_config.json](../../results/inference_pipeline/latest/inference_config.json) | 입력 규격·임계값·파일 경로·해시 |
| [model_config.json](../../results/ai_models/autoencoder/latest/model_config.json) | Autoencoder 구조·학습 설정 |
| [model_weights.pt](../../results/ai_models/autoencoder/latest/model_weights.pt) | 학습한 가중치 |
| [normalization_config.json](../../results/evaluation_dataset/latest/normalization_config.json) | 기존 Train 산출 표준화 설정 |

- 실행 환경: NumPy·pandas·PyTorch 설치 필요
- 검증 환경: Colab CUDA·동일 장치에서 저장 점수와 경보 재현 확인
- CPU: 장치 지정 가능·현재 문서에서 CPU 재현 검증 완료로 간주하지 않음
- 설정 불러오기: 모델 설정·가중치·표준화 파일의 SHA-256 확인
- 모듈 상태: `load_pipeline()`에서 단일 모델을 모듈 전역으로 설정·여러 모델 동시 서비스용 구조는 후속 개선 필요

## 2. 입력 규격

| 항목 | 규격 |
| --- | --- |
| 배열 형태 | `(구간 수, 30, 4)` |
| 변수 순서 | `motion_index`, `motion_ma3`, `motion_residual_ma3`, `motion_delta1` |
| 원본 배열 | 표준화 전 값·정밀도 보존을 위한 float64 |
| 마스크 | 같은 형태의 bool 또는 0/1 배열·True 또는 1은 유효 |
| 무효 위치 | 표준화 후 0으로 채움·복원 오차에서 제외 |
| 유효 위치 | 유한한 값 필수·NaN 또는 무한대는 오류 |

- 원본 숫자의 float32 저장 후 float64 변환: 이미 손실된 정밀도 복원 불가
- 0의 의미: 유효한 0과 결측 대체 0을 마스크로 구분
- 시계열 준비: 환자·장비 그룹 및 연속 구간의 경계 보존·시각 정렬·기존 전처리 정의 유지
- 파생 변수: 기존 전처리와 동일한 결측·충돌·연속성 기준으로 산출·각 30시점 구간 시작에서 임의 재계산 금지
- 실제 센서 원본만 전달하는 기능·실시간 윈도우 누적·파생 변수 생성: 모듈에 미포함
- 표준화된 배열 사용 시: `predict_windows()` 호출·이중 표준화 방지
- 표준화 전 배열 사용 시: `predict_raw_windows()` 호출

## 3. 저장 모델 불러오기 예시

- 실행 전제: 기존 Google Drive 프로젝트 경로와 참조 파일 유지
- 통합본: 파일 크기로 GitHub 미포함·전처리 재실행 시 `/content/drive/MyDrive/risk_project/data/patient_model_dataset.csv`에 별도 배치
- 아래 예시: 이미 생성한 평가 원본 배열 사용·통합본 CSV를 직접 불러오지 않음
- 신규 배열 추론 전: `load_pipeline()` 먼저 실행
- 예시 검증 자료: Test 대신 정밀도 복원 Validation 원본 사용

```python
# 1.1 저장 추론 모듈과 설정 불러오기
from pathlib import Path
import importlib.util
import numpy as np

BASE_DIR = Path('/content/drive/MyDrive/risk_project')
INFERENCE_DIR = BASE_DIR / 'results/inference_pipeline/latest'

spec = importlib.util.spec_from_file_location(
    'movement_inference',
    INFERENCE_DIR / 'movement_inference.py',
)
inference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inference)

# 현재 CUDA 검증 환경 사용·CPU 사용 시 별도 재현 확인 필요
info = inference.load_pipeline(
    INFERENCE_DIR / 'inference_config.json',
    device='cuda',
)
print(info)
```

```python
# 1.2 정밀도 보존 Validation 원본으로 추론 실행
validation_path = (
    BASE_DIR
    / 'results/evaluation_dataset/precision_recovery/latest'
    / 'validation_raw_float64.npz'
)

with np.load(validation_path, allow_pickle=False) as data:
    raw_values = data['X_raw'].copy()
    masks = data['feature_mask'].copy()
    sample_ids = data['sample_ids'].astype(str)
    feature_names = data['feature_names'].astype(str).tolist()

if feature_names != inference.FEATURE_ORDER:
    raise ValueError('입력 변수 순서 불일치')
if raw_values.dtype != np.dtype('float64'):
    raise ValueError('원본 값의 정밀도 보존 여부 확인 필요')

results = inference.predict_raw_windows(
    raw_values,
    masks,
    batch_size=128,
)
results.insert(0, 'sample_id', sample_ids)
print(results.head())
```

## 4. 출력 해석

| 열 | 의미 |
| --- | --- |
| `window_position` | 입력 배열 내 구간 위치 |
| `score` | 유효 위치 평균 제곱 복원 오차·높을수록 복원하기 어려운 패턴 |
| `prediction` | 점수 ≥ 임계값이면 1·미만이면 0·판정 불가 시 결측 |
| `valid_value_count` | 30×4칸 중 유효한 값의 수·최대 120 |
| `status` | `scored`: 산출 완료·`unscorable`: 전체 유효값 부재 |

- 점수·경보: 통제된 변형 실험 기준·실제 환자 위험 확률 또는 확정 진단이 아님
- 부분 결측: 남은 유효값으로 점수 계산·최소 유효 비율 기준은 미정
- 우선순위 활용: 동일 모델·동일 처리 조건의 점수 비교 가능·임상 우선순위 타당성 미검증
- 현재 임계값: `0.0732409656047821`·Validation 주 평가 오탐률 약 91.23%

## 5. 정밀도 문제와 복원 기록

- 기존 저장: 표준화는 원래 값에서 계산한 뒤 float32로 저장·`X_raw`도 별도로 float32로 저장
- 문제: 반올림된 `X_raw` 재표준화 시 입력 미세 차이 발생
- 관측 결과: 648개 중 1개 경보 불일치·기존 점수는 임계값과 정확히 동일
- 해결: 2번 노트북의 입력 쌍을 복원해 float64 원본을 별도 저장·기존 평가 파일 유지
- 복원 파일: [validation_raw_float64.npz](../../results/evaluation_dataset/precision_recovery/latest/validation_raw_float64.npz)
- 연결 정보: [recovery_config.json](../../results/evaluation_dataset/precision_recovery/latest/recovery_config.json)
- 확인 결과: 표준화 입력·마스크 완전 일치·점수 최대 절대 차이 0.0·경보 완전 일치
- 경보 일치를 위한 임의 임계값 변경·점수 반올림·허용오차 경보 규칙 추가: 미수행

## 6. 파일 이동·재실행 시 확인

- `load_pipeline()`의 기준: 설정 파일에 저장된 절대 경로
- GitHub 상대 링크: 자료 탐색용·설정 내부 절대 경로를 자동 변경하지 않음
- 다른 컴퓨터·Drive 경로로 이동 시: `inference_config.json`의 `artifacts` 중 모델 설정·가중치·표준화 설정 경로 갱신
- 같은 파일을 이동한 경우: 파일 내용 SHA-256 유지
- 설정 파일 자체 수정 시: 수정된 파일을 참조하는 상위 설정의 해시도 일관되게 갱신·변경 전 버전 보존
- 해시 불일치: 검사 제거 대신 참조 버전·변경 내용 확인
- 전체 재학습 없이 추론: 저장 모델·설정·모듈만 불러오기
- 재현 확인: [Validation 추론 결과](../../results/inference_pipeline/latest/validation_inference.csv)와 표본 ID 순서·점수·경보 비교
- 실시간 적용 전: 최소 유효값 기준·오탐 감소·실시간 파생 변수 생성·서비스 인터페이스 추가 검증
